"""Structured diagnostic extraction for common compilers and test runners.

Phase 4 §2.4 item 1.  Parses raw stdout/stderr from pytest, Python tracebacks,
ruff, mypy, pyright, tsc, eslint, rustc/cargo, go test/build, and
gcc/clang/msvc into normalized :class:`StructuredDiagnostic` records
(``path``, ``line``, ``col``, ``severity``, ``code``, ``message``,
``test_name``).  Tool results attach a compact summary rendered by
:func:`render_diagnostics_summary` so the exact ``path:line:col`` survives
output folding.

Parsing is pure and synchronous; callers running on the event loop must
offload large outputs (``cmd_diff.attach_output_footer`` does this via
:func:`asyncio.to_thread`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import orjson
import regex as re

#: ANSI escape sequence stripper (SGR colors etc.).
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

#: Default cap on returned diagnostics (keeps tool output compact).
MAX_DIAGNOSTICS = 200

#: ``path`` alternatives shared by the location patterns: Windows drive path
#: (``C:\\dir\\file.py``) first, then any colon-free path segment.
_WIN_PATH = r"[A-Za-z]:[\\/][^:\n]+"
_POSIX_PATH = r"[^:\n]+"
_PATH_ALT = rf"(?:{_WIN_PATH}|{_POSIX_PATH})"


@dataclass(frozen=True, slots=True)
class StructuredDiagnostic:
    """One normalized diagnostic with stable location and identity fields."""

    path: str = ""
    line: int = 0
    col: int = 0
    severity: str = "error"
    code: str = ""
    message: str = ""
    test_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "test_name": self.test_name,
        }

    def location(self) -> str:
        """``path:line:col`` (col/line elided when zero)."""
        if not self.path:
            return "<output>"
        if self.line <= 0:
            return self.path
        if self.col <= 0:
            return f"{self.path}:{self.line}"
        return f"{self.path}:{self.line}:{self.col}"

    def identity(self) -> tuple[str, str, str, str]:
        """Stable identity ignoring line drift (used for run-to-run deltas)."""
        return (
            self.path.replace("\\", "/"),
            self.code,
            self.message.strip(),
            self.test_name or "",
        )

    @property
    def is_failure(self) -> bool:
        return self.severity.lower() in ("error", "fatal error", "fatal")


def _normalize_severity(raw: str) -> str:
    value = raw.strip().lower()
    if value in ("fatal error", "fatal"):
        return "error"
    if value in ("warning", "warn"):
        return "warning"
    if value in ("note", "remark"):
        return "note"
    if value in ("information", "info"):
        return "info"
    return value or "error"


def format_diagnostic_line(
    diag: StructuredDiagnostic, *, include_test_name: bool = True
) -> str:
    """Render one compact diagnostic line (exact ``path:line:col`` first)."""
    parts = [diag.location(), diag.severity]
    if diag.code:
        parts.append(f"[{diag.code}]")
    line = " ".join(parts)
    if diag.message:
        message = diag.message.strip()
        if len(message) > 240:
            message = message[:237].rstrip() + "…"
        line += f": {message}"
    if include_test_name and diag.test_name:
        line += f" (test: {diag.test_name})"
    return line


def render_diagnostics_summary(
    diagnostics: list[StructuredDiagnostic],
    *,
    header: str | None = "Diagnostics",
    max_items: int = 40,
    include_test_name: bool = True,
) -> str:
    """Render diagnostics as compact lines preserving exact locations.

    Returns ``""`` for an empty list.  *header=None* omits the header line
    (used by :mod:`cmd_diff` when rendering sub-sections).
    """
    if not diagnostics:
        return ""
    capped = diagnostics[: max(1, max_items)]
    lines: list[str] = []
    if header:
        lines.append(f"{header} ({len(diagnostics)}):")
    for diag in capped:
        prefix = "  " if header is not None else ""
        lines.append(f"{prefix}{format_diagnostic_line(diag, include_test_name=include_test_name)}")
    if len(diagnostics) > len(capped):
        lines.append(f"  … and {len(diagnostics) - len(capped)} more")
    return "\n".join(lines)


# ── pytest ───────────────────────────────────────────────────────────────────

_PYTEST_BLOCK_RE = re.compile(r"^_{3,}\s*(?P<name>.+?)\s*_{3,}$")
_PYTEST_FAIL_RE = re.compile(
    r"^(?P<kind>FAILED|ERROR)\s+(?P<nodeid>\S+)(?:\s+-\s+(?P<msg>.*))?$"
)
_PYTEST_FAIL_VERBOSE_RE = re.compile(
    r"^(?P<nodeid>\S+::\S+)\s+(?P<kind>FAILED|ERROR)(?:\s+-\s+(?P<msg>.*))?$"
)
_PYTEST_LOC_RE = re.compile(
    rf"^(?P<path>{_PATH_ALT}):(?P<line>\d+):\s*(?P<msg>.*)$"
)


def _looks_like_path(text: str) -> bool:
    if not text:
        return False
    if "/" in text or "\\" in text:
        return True
    lowered = text.lower()
    return lowered.endswith((".py", ".pyi", ".js", ".ts", ".tsx", ".jsx"))


def _parse_pytest(text: str) -> list[StructuredDiagnostic]:
    lines = text.splitlines()
    blocks: list[dict[str, Any]] = []
    lookup: dict[str, dict[str, Any]] = {}
    i = 0
    while i < len(lines):
        m = _PYTEST_BLOCK_RE.match(lines[i])
        if m is None:
            i += 1
            continue
        name = m.group("name").strip()
        info: dict[str, Any] = {"name": name, "path": "", "line": 0, "msg": ""}
        i += 1
        e_message = ""
        while i < len(lines) and not _PYTEST_BLOCK_RE.match(lines[i]):
            line = lines[i]
            if line.startswith("====") or line.startswith("----"):
                break
            if not info["path"]:
                lm = _PYTEST_LOC_RE.match(line)
                if lm is not None:
                    info["path"] = lm.group("path").strip()
                    info["line"] = int(lm.group("line"))
                    info["msg"] = lm.group("msg").strip()
            stripped = line.lstrip()
            if stripped.startswith("E ") or stripped == "E":
                msg = stripped[1:].strip()
                if msg:
                    e_message = msg
            i += 1
        if e_message:
            info["msg"] = e_message
        blocks.append(info)
        keys = [name, name.replace("::", ".")]
        leaf = name.rsplit("::", 1)[-1]
        keys.append(leaf)
        if "." in leaf:
            keys.append(leaf.rsplit(".", 1)[-1])
        for key in keys:
            lookup.setdefault(key, info)

    out: list[StructuredDiagnostic] = []
    found_summary = False
    for line in lines:
        match = _PYTEST_FAIL_RE.match(line)
        if match is None:
            match = _PYTEST_FAIL_VERBOSE_RE.match(line)
        if match is None:
            continue
        found_summary = True
        kind = match.group("kind")
        nodeid = match.group("nodeid")
        msg = (match.group("msg") or "").strip()
        test_name = nodeid
        path = ""
        line_no = 0
        block: dict[str, Any] | None = None
        if "::" in nodeid:
            path_part, _, test_part = nodeid.partition("::")
            if _looks_like_path(path_part):
                path = path_part
            leaf = test_part.replace("::", ".")
            block = lookup.get(test_part) or lookup.get(leaf) or lookup.get(
                leaf.rsplit(".", 1)[-1]
            )
        else:
            if _looks_like_path(nodeid):
                path = nodeid
            block = lookup.get(nodeid)
        if block is not None:
            if not path and block.get("path"):
                path = str(block["path"])
            line_no = int(block.get("line") or 0)
            if not msg and block.get("msg"):
                msg = str(block["msg"])
        if not msg:
            msg = "test failed" if kind == "FAILED" else "error during test"
        out.append(
            StructuredDiagnostic(
                path=path,
                line=line_no,
                col=0,
                severity="error",
                code="pytest",
                message=msg,
                test_name=test_name,
            )
        )

    if not found_summary:
        for block in blocks:
            path = str(block.get("path") or "")
            if not path:
                continue
            msg = str(block.get("msg") or "") or "test failed"
            out.append(
                StructuredDiagnostic(
                    path=path,
                    line=int(block.get("line") or 0),
                    col=0,
                    severity="error",
                    code="pytest",
                    message=msg,
                    test_name=str(block.get("name") or "") or None,
                )
            )
    return out


# ── Python tracebacks ────────────────────────────────────────────────────────

_PY_TB_START_RE = re.compile(r"^\s*Traceback \(most recent call last\):")
_PY_TB_FRAME_RE = re.compile(r'^\s*File "(?P<path>[^"]+)", line (?P<line>\d+)(?:, in .*)?$')
_PY_EXC_RE = re.compile(r"^(?P<exc>[A-Za-z_][\w.]*)(?::\s*(?P<msg>.*))?$")


def _parse_python_tracebacks(text: str) -> list[StructuredDiagnostic]:
    lines = text.splitlines()
    out: list[StructuredDiagnostic] = []
    i = 0
    while i < len(lines):
        if not _PY_TB_START_RE.match(lines[i]):
            i += 1
            continue
        frames: list[tuple[str, int]] = []
        j = i + 1
        while j < len(lines):
            line = lines[j]
            fm = _PY_TB_FRAME_RE.match(line)
            if fm is not None:
                frames.append((fm.group("path"), int(fm.group("line"))))
                j += 1
                continue
            if line.startswith((" ", "\t")):
                j += 1
                continue
            break
        if j < len(lines) and frames:
            em = _PY_EXC_RE.match(lines[j])
            if em is not None:
                exc = em.group("exc")
                if exc != "Traceback":
                    msg = (em.group("msg") or "").strip()
                    path, line_no = frames[-1]
                    out.append(
                        StructuredDiagnostic(
                            path=path,
                            line=line_no,
                            col=0,
                            severity="error",
                            code=exc,
                            message=msg,
                        )
                    )
        i = max(j, i + 1)
    return out


# ── ruff ─────────────────────────────────────────────────────────────────────

_RUFF_TEXT_RE = re.compile(
    rf"^(?P<path>{_PATH_ALT}):(?P<line>\d+):(?P<col>\d+):\s*"
    r"(?P<code>[A-Z]+[0-9]+)\s*(?:\[\*\]\s*)?(?P<msg>.*)$"
)


def _ruff_code_severity(code: str) -> str:
    upper = code.upper()
    if upper.startswith("W"):
        return "warning"
    return "error"


def _parse_ruff(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    stripped = text.strip()
    if stripped.startswith("["):
        try:
            data = orjson.loads(stripped)
        except Exception:
            data = None
        if isinstance(data, list) and data:
            entries = [item for item in data if isinstance(item, dict)]
            if entries and all(
                "filename" in item or "code" in item for item in entries
            ):
                for item in entries:
                    location = item.get("location")
                    row = 0
                    col = 0
                    if isinstance(location, dict):
                        try:
                            row = int(location.get("row") or 0)
                            col = int(location.get("column") or 0)
                        except (TypeError, ValueError):
                            row = col = 0
                    code = str(item.get("code") or "")
                    out.append(
                        StructuredDiagnostic(
                            path=str(item.get("filename") or ""),
                            line=row,
                            col=col,
                            severity=_ruff_code_severity(code) if code else "error",
                            code=code,
                            message=str(item.get("message") or "").strip(),
                        )
                    )
                return out
    for line in text.splitlines():
        m = _RUFF_TEXT_RE.match(line)
        if m is None:
            continue
        code = m.group("code")
        out.append(
            StructuredDiagnostic(
                path=m.group("path").strip(),
                line=int(m.group("line")),
                col=int(m.group("col")),
                severity=_ruff_code_severity(code),
                code=code,
                message=m.group("msg").strip(),
            )
        )
    return out


# ── mypy / gcc / clang (``path:line[:col]: severity: message [code]``) ───────

_LOC_OPT_COL_RE = re.compile(
    rf"^(?P<path>{_PATH_ALT}):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<rest>.*)$"
)
_SEV_REST_RE = re.compile(
    r"^(?P<sev>fatal error|error|warning|note|remark):\s*(?P<msg>.*)$"
)
_TRAILING_CODE_RE = re.compile(r"\s+\[(?P<code>[A-Za-z0-9_.\-,]+)\]\s*$")


def _parse_path_line_severity(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    for line in text.splitlines():
        m = _LOC_OPT_COL_RE.match(line)
        if m is None:
            continue
        rest = m.group("rest")
        sm = _SEV_REST_RE.match(rest)
        if sm is None:
            continue
        sev = _normalize_severity(sm.group("sev"))
        msg = sm.group("msg").strip()
        code = ""
        cm = _TRAILING_CODE_RE.search(msg)
        if cm is not None:
            code = cm.group("code").lstrip("-")
            msg = msg[: cm.start()].rstrip()
        out.append(
            StructuredDiagnostic(
                path=m.group("path").strip(),
                line=int(m.group("line")),
                col=int(m.group("col")) if m.group("col") else 0,
                severity=sev,
                code=code,
                message=msg,
            )
        )
    return out


# ── pyright ──────────────────────────────────────────────────────────────────

_PYRIGHT_RE = re.compile(
    rf"^\s*(?P<path>{_PATH_ALT}):(?P<line>\d+):(?P<col>\d+)\s+-\s+"
    r"(?P<sev>error|warning|information|info):\s*(?P<msg>.*)$"
)
_PYRIGHT_CODE_RE = re.compile(r"\s+\((?P<code>[A-Za-z0-9_.]+)\)\s*$")


def _parse_pyright(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    for line in text.splitlines():
        m = _PYRIGHT_RE.match(line)
        if m is None:
            continue
        msg = m.group("msg").strip()
        code = ""
        cm = _PYRIGHT_CODE_RE.search(msg)
        if cm is not None:
            code = cm.group("code")
            msg = msg[: cm.start()].rstrip()
        out.append(
            StructuredDiagnostic(
                path=m.group("path").strip(),
                line=int(m.group("line")),
                col=int(m.group("col")),
                severity=_normalize_severity(m.group("sev")),
                code=code,
                message=msg,
            )
        )
    return out


# ── tsc ──────────────────────────────────────────────────────────────────────

_TSC_PAREN_RE = re.compile(
    r"^(?P<path>[^\n(]+?)\((?P<line>\d+),(?P<col>\d+)\):\s*"
    r"(?P<sev>error|warning)\s+(?P<code>TS\d+):\s*(?P<msg>.*)$"
)
_TSC_DASH_RE = re.compile(
    rf"^(?P<path>{_PATH_ALT}):(?P<line>\d+):(?P<col>\d+)\s+-\s+"
    r"(?P<sev>error|warning)\s+(?P<code>TS\d+):\s*(?P<msg>.*)$"
)
_TSC_BARE_RE = re.compile(
    r"^(?P<sev>error|warning)\s+(?P<code>TS\d+):\s*(?P<msg>.*)$"
)


def _parse_tsc(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    for line in text.splitlines():
        m = _TSC_PAREN_RE.match(line) or _TSC_DASH_RE.match(line)
        if m is not None:
            out.append(
                StructuredDiagnostic(
                    path=m.group("path").strip(),
                    line=int(m.group("line")),
                    col=int(m.group("col")),
                    severity=_normalize_severity(m.group("sev")),
                    code=m.group("code"),
                    message=m.group("msg").strip(),
                )
            )
            continue
        m = _TSC_BARE_RE.match(line)
        if m is not None:
            out.append(
                StructuredDiagnostic(
                    path="",
                    line=0,
                    col=0,
                    severity=_normalize_severity(m.group("sev")),
                    code=m.group("code"),
                    message=m.group("msg").strip(),
                )
            )
    return out


# ── eslint ───────────────────────────────────────────────────────────────────

_ESLINT_RULE_RE = re.compile(
    r"^\s+(?P<line>\d+):(?P<col>\d+)\s+(?P<sev>error|warning)\s+"
    r"(?P<msg>.+?)\s{2,}(?P<code>\S.*)$"
)
_ESLINT_RULE_NOSPEC_RE = re.compile(
    r"^\s+(?P<line>\d+):(?P<col>\d+)\s+(?P<sev>error|warning)\s+(?P<msg>.*)$"
)
_ESLINT_COMPACT_RE = re.compile(
    rf"^(?P<path>{_PATH_ALT}):\s*line (?P<line>\d+),\s*col (?P<col>\d+),\s*"
    r"(?P<sev>Error|Warning)\s*-\s*(?P<msg>.*?)(?:\s+\((?P<code>[^()]+)\))?$"
)


def _looks_like_eslint_file_header(line: str) -> bool:
    if not line or line[0].isspace():
        return False
    stripped = line.strip()
    if stripped.startswith(("✖", "✔", "problems", "error", "warning")):
        return False
    return _looks_like_path(stripped)


def _parse_eslint(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    current_file = ""
    for line in text.splitlines():
        compact = _ESLINT_COMPACT_RE.match(line)
        if compact is not None:
            out.append(
                StructuredDiagnostic(
                    path=compact.group("path").strip(),
                    line=int(compact.group("line")),
                    col=int(compact.group("col")),
                    severity=_normalize_severity(compact.group("sev")),
                    code=(compact.group("code") or "").strip(),
                    message=compact.group("msg").strip(),
                )
            )
            continue
        m = _ESLINT_RULE_RE.match(line)
        if m is None:
            m = _ESLINT_RULE_NOSPEC_RE.match(line)
        if m is not None and current_file:
            code = ""
            if "code" in m.groupdict() and m.group("code"):
                code = m.group("code").strip()
            out.append(
                StructuredDiagnostic(
                    path=current_file,
                    line=int(m.group("line")),
                    col=int(m.group("col")),
                    severity=_normalize_severity(m.group("sev")),
                    code=code,
                    message=m.group("msg").strip(),
                )
            )
            continue
        if _looks_like_eslint_file_header(line):
            current_file = line.strip()
    return out


# ── rustc / cargo ────────────────────────────────────────────────────────────

_RUST_HEADER_RE = re.compile(
    r"^(?P<sev>error|warning|note)(?:\[(?P<code>[A-Z]\d+)\])?:\s*(?P<msg>.*)$"
)
_RUST_ARROW_RE = re.compile(
    rf"^\s*-->\s+(?P<path>{_PATH_ALT}):(?P<line>\d+):(?P<col>\d+)\s*$"
)


def _parse_rust(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    pending: tuple[str, str, str] | None = None
    for line in text.splitlines():
        header = _RUST_HEADER_RE.match(line)
        if header is not None:
            pending = (
                _normalize_severity(header.group("sev")),
                header.group("code") or "",
                header.group("msg").strip(),
            )
            continue
        arrow = _RUST_ARROW_RE.match(line)
        if arrow is not None:
            if pending is not None:
                sev, code, msg = pending
                out.append(
                    StructuredDiagnostic(
                        path=arrow.group("path").strip(),
                        line=int(arrow.group("line")),
                        col=int(arrow.group("col")),
                        severity=sev,
                        code=code,
                        message=msg,
                    )
                )
                pending = None
            continue
        if pending is not None and line and not line[0].isspace():
            pending = None
    return out


# ── go test / build ──────────────────────────────────────────────────────────

_GO_COMPILE_RE = re.compile(
    rf"^(?P<path>{_PATH_ALT}\.go):(?P<line>\d+)(?::(?P<col>\d+))?:\s*(?P<msg>.+)$"
)
_GO_TEST_FAIL_RE = re.compile(r"^--- FAIL: (?P<test>\S+)")
_GO_TEST_LOC_RE = re.compile(
    r"^\s+(?P<path>[^\s:]+_test\.go):(?P<line>\d+):\s*(?P<msg>.*)$"
)


def _parse_go(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    pending_test: str | None = None
    for line in text.splitlines():
        fail = _GO_TEST_FAIL_RE.match(line)
        if fail is not None:
            pending_test = fail.group("test")
            continue
        loc = _GO_TEST_LOC_RE.match(line)
        if loc is not None:
            out.append(
                StructuredDiagnostic(
                    path=loc.group("path"),
                    line=int(loc.group("line")),
                    col=0,
                    severity="error",
                    code="go-test",
                    message=loc.group("msg").strip(),
                    test_name=pending_test,
                )
            )
            continue
        if line.startswith(("PASS", "ok ", "FAIL\t", "?")):
            pending_test = None
            continue
        compile_match = _GO_COMPILE_RE.match(line)
        if compile_match is not None and not line.startswith("#"):
            out.append(
                StructuredDiagnostic(
                    path=compile_match.group("path").strip(),
                    line=int(compile_match.group("line")),
                    col=int(compile_match.group("col")) if compile_match.group("col") else 0,
                    severity="error",
                    code="go",
                    message=compile_match.group("msg").strip(),
                )
            )
    return out


# ── msvc ─────────────────────────────────────────────────────────────────────

_MSVC_RE = re.compile(
    r"^(?P<path>[^\s(]+?)\((?P<line>\d+)(?:,(?P<col>\d+))?\):\s*"
    r"(?P<sev>fatal error|error|warning|note)\s+(?P<code>(?!TS)[A-Z]+\d+):\s*(?P<msg>.*)$"
)


def _parse_msvc(text: str) -> list[StructuredDiagnostic]:
    out: list[StructuredDiagnostic] = []
    for line in text.splitlines():
        m = _MSVC_RE.match(line)
        if m is None:
            continue
        out.append(
            StructuredDiagnostic(
                path=m.group("path").strip(),
                line=int(m.group("line")),
                col=int(m.group("col")) if m.group("col") else 0,
                severity=_normalize_severity(m.group("sev")),
                code=m.group("code"),
                message=m.group("msg").strip(),
            )
        )
    return out


# ── public API ───────────────────────────────────────────────────────────────

_PARSERS = (
    _parse_pytest,
    _parse_python_tracebacks,
    _parse_rust,
    _parse_go,
    _parse_tsc,
    _parse_pyright,
    _parse_eslint,
    _parse_ruff,
    _parse_path_line_severity,
    _parse_msvc,
)


def _dedupe(diagnostics: list[StructuredDiagnostic]) -> list[StructuredDiagnostic]:
    seen: set[tuple[str, int, int, str, str, str, str]] = set()
    out: list[StructuredDiagnostic] = []
    for diag in diagnostics:
        key = (
            diag.path.replace("\\", "/"),
            diag.line,
            diag.col,
            diag.severity,
            diag.code,
            diag.message,
            diag.test_name or "",
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(diag)
    return out


def extract_diagnostics(
    text: str,
    *,
    max_diagnostics: int = MAX_DIAGNOSTICS,
) -> list[StructuredDiagnostic]:
    """Extract normalized diagnostics from raw compiler/test output.

    Pure function, never raises.  The returned list preserves discovery order
    and contains no duplicates.
    """
    if not text or not isinstance(text, str):
        return []
    try:
        cleaned = _ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
        collected: list[StructuredDiagnostic] = []
        for parser in _PARSERS:
            try:
                collected.extend(parser(cleaned))
            except Exception:
                continue
        result = _dedupe(collected)
        if max_diagnostics > 0 and len(result) > max_diagnostics:
            result = result[:max_diagnostics]
        return result
    except Exception:
        return []


def diagnostics_to_dicts(
    diagnostics: list[StructuredDiagnostic],
) -> list[dict[str, Any]]:
    return [d.to_dict() for d in diagnostics]


def diagnostics_from_dicts(items: Any) -> list[StructuredDiagnostic]:
    if not isinstance(items, list):
        return []
    out: list[StructuredDiagnostic] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            out.append(
                StructuredDiagnostic(
                    path=str(item.get("path") or ""),
                    line=int(item.get("line") or 0),
                    col=int(item.get("col") or 0),
                    severity=str(item.get("severity") or "error"),
                    code=str(item.get("code") or ""),
                    message=str(item.get("message") or ""),
                    test_name=(
                        str(item["test_name"])
                        if item.get("test_name") is not None
                        else None
                    ),
                )
            )
        except Exception:
            continue
    return out


__all__ = [
    "MAX_DIAGNOSTICS",
    "StructuredDiagnostic",
    "diagnostics_from_dicts",
    "diagnostics_to_dicts",
    "extract_diagnostics",
    "format_diagnostic_line",
    "render_diagnostics_summary",
]
