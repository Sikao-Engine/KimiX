"""kimix_native.tools - line hashing, string find, grep line scan, security.

Native implementations live in ``runtime_py.tools`` (compiled kernels, GIL
released). The ``_compat`` mirrors below replicate the reference algorithms
from the kimi-agent repo (hash_line.py::compute_line_hash, find_str.py::
find_in_file, grep_local.py backup_grep line scanning, security.py,
file/bash/safety.py, file/bash/output_enhance.py, background/utils.py,
grep_local.py newline kernels), so ``use_native("TOOLS") is False`` yields
bit-identical behavior.

Public API:
  - line_hash(line, seed=0) -> int            (xxh32 & 0xFF of the filtered line)
  - line_hashes(content, seed=0) -> list[int] (chained per-line hashes, ints)
  - compute_line_hashes(content) -> list[str] (reference-shaped: 2-char nibble
      strings, HASH_SEED chain; exactly the reference's cumulative hashes for
      LF/CRLF files)
  - find_in_file(content, needle, case_sensitive=False, path="") -> list[dict]
      reference-shaped {file, line, column, content} records (1-based)
  - scan_lines(content, pattern, case_insensitive=True) -> list[(line_index,
      byte_offset, line_len)]   (0-based line index; literal-pattern matcher)
  - scan_lines_cb(content, callback) -> list[(line_index, byte_offset,
      line_len)]   (per-line Python matcher; offsets stay native)

Micro-compression kernels (plan 016):
  - compress_intra_line_dedup(text, threshold=2000, max_unit=2048) -> str
  - compress_collapse_whitespace(text, kind="log", config=None) -> str
  - compress_renumber_lines(text) -> str
  - compress_strip_control_noise(text) -> str

Security / shell-safety kernels (plan: commit 0582e09 "Study from hermes"):
  - redact_sensitive_output(output) -> str           (WIRED in security.py)
  - scrub_child_env(env) -> dict                     (WIRED in security.py)
  - validate_workdir(workdir) -> str|None            (SHIM-ONLY: exposed +
      parity-tested; the app keeps its Python body -- per-call boundary
      overhead exceeds the gain for a trivial char scan)
  - bounded_append(content, text, cap) -> (str, bool) (WIRED in
      background/utils.py)
  - command_detection_variants(command) -> list[str]  (shim-exposed; used
      internally by check_hardline_blocked)
  - detect_hardline_command(command) -> (bool, str|None) (shim-exposed)
  - check_hardline_blocked(command) -> (bool, str|None) (WIRED in
      file/bash/safety.py)
  - foreground_background_guidance(command) -> str|None (WIRED in
      file/bash/safety.py)
  - base_command_name(command) -> str                 (exit attribution)
  - classify_exit(command, exit_code) -> (expected_reason, meaning)
  - is_simple_search(command) -> bool
  - interpret_exit_code(command, exit_code) -> str|None (WIRED
      in file/bash/output_enhance.py)
  - is_expected_exit(command, exit_code) -> bool      (WIRED
      in file/bash/output_enhance.py)
    - annotate_failure(output, command, exit_code) -> str|None (WIRED in
        file/bash/output_enhance.py)
    - shell_exit_hint(tool, command, exit_code, output) -> str|None (pure
        Python; shell-level codes; WIRED in file/bash/output_enhance.py)
  - pattern_has_regex_newline(pattern) -> bool        (WIRED in grep_local.py)
  - multiline_pattern(pattern) -> str                 (WIRED in grep_local.py)

Native-path notes (documented deviations):
  - find_in_file and scan_lines fold ASCII A-Z only (the reference uses full
    Unicode str.lower()); content or patterns with any non-ASCII byte are
    routed to _compat.
  - All security/shell/grep-pattern kernels run natively ONLY on pure-ASCII
    input (str.isascii()); non-ASCII input routes to the verbatim _compat
    mirror (Python ``regex`` \\s/\\w/\\b and .lower()/.isalpha() are
    Unicode-aware; the native scanners use ASCII [ \t\n\r\f\v] /
    [A-Za-z0-9_] / ASCII word boundary, which is bit-exact on ASCII).
  - bounded_append / validate_workdir are pure string math: any str is fine
    natively (validate_workdir also accepts None).
  - line_hash/line_hashes are Unicode-exact (the kernel embeds the Unicode
    whitespace + alnum tables) and run natively on any UTF-8 input.
"""

from __future__ import annotations

import io
import json

import fnmatch as _fnmatch
import re as _re
import regex as re
import orjson

from . import _native, _structure, use_native
from ._common import _dec, _enc, _compact

NIBBLE_STR = "ZPMQVRWSNKTXJBYH"
HASH_SEED = 0


# ---------------------------------------------------------------------------
# Inlined helpers formerly imported from the removed json/soul shims
# (kimix_native.json / kimix_native.soul were deleted — the native kernels
# they wrapped measured <2x faster than Python and were removed; the kept
# tools kernel still needs these pure-Python helpers).
# ---------------------------------------------------------------------------


def _compat_indent2(obj) -> bytes:
    """orjson OPT_INDENT_2-style pretty bytes (2-space indent, raw UTF-8).

    Uses orjson's OPT_INDENT_2 directly when possible (byte-identical to the
    native serializer for JSON-able values); falls back to the hand-rolled
    renderer for values orjson rejects (lone surrogates, >64-bit ints).
    """
    try:
        return orjson.dumps(obj, option=orjson.OPT_INDENT_2)
    except (TypeError, ValueError):
        return _enc(_render_indent2(obj, 0))


def _esc_indent2(s: str) -> str:
    out = []
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20:
            out.append("\\u%04x" % o)
        else:
            out.append(ch)
    return "".join(out)


def _render_indent2(v, level: int) -> str:
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, (int, float)):
        if isinstance(v, float):
            r = repr(v)
            if "e" not in r and "E" not in r and "." not in r:
                r += ".0"
            return r
        return str(v)
    if isinstance(v, str):
        return '"' + _esc_indent2(v) + '"'
    if isinstance(v, list):
        if not v:
            return "[]"
        pad = "  " * (level + 1)
        items = [pad + _render_indent2(x, level + 1) for x in v]
        return "[\n" + ",\n".join(items) + "\n" + "  " * level + "]"
    if isinstance(v, dict):
        if not v:
            return "{}"
        pad = "  " * (level + 1)
        items = [pad + '"' + _esc_indent2(str(k)) + '": ' + _render_indent2(x, level + 1)
                 for k, x in v.items()]
        return "{\n" + ",\n".join(items) + "\n" + "  " * level + "}"
    return '"' + _esc_indent2(str(v)) + '"'


_ROLE_TO_INT = {"system": 0, "user": 1, "assistant": 2, "tool": 3}

# content-part "type" -> part_kind (0 text 1 think 2 tool_call 3 image
# 4 audio 5 file 6 other)
_PART_TYPE_KIND = {
    "text": 0,
    "think": 1,
    "tool_call": 2,
    "image_url": 3,
    "audio_url": 4,
    "video_url": 5,
    "file": 5,
}


def _part_kind(part: dict) -> int:
    return _PART_TYPE_KIND.get(part.get("type", ""), 6)


def _part_dump(part: dict) -> bytes:
    """exclude_none part dump (what the payload builder embeds verbatim)."""
    return _compact({k: v for k, v in part.items() if v is not None})


def _encode_message(msg: dict, buf: bytearray, spans: dict) -> None:
    """Append the message's strings to the shared buffer, recording spans."""
    role = _ROLE_TO_INT.get(msg.get("role"), 1)
    spans["roles"].append(role)
    # tool_call_id
    tcid = msg.get("tool_call_id")
    if tcid is None:
        spans["tool_call_ids"].append(None)
    else:
        data = _enc(tcid)
        start = len(buf)
        buf += data
        spans["tool_call_ids"].append((start, start + len(data)))
    # tool_calls
    tcs = msg.get("tool_calls")
    if tcs is None:
        spans["tool_calls"].append(None)
    else:
        call_spans = []
        for tc in tcs:
            fn = tc.get("function", {})
            tid = _enc(tc.get("id", ""))
            name = _enc(fn.get("name", ""))
            args = fn.get("arguments")
            id_s = len(buf)
            buf += tid
            id_e = len(buf)
            name_s = len(buf)
            buf += name
            name_e = len(buf)
            if args is None:
                args_s = -1
                args_e = 0
            else:
                adata = _enc(args)
                args_s = len(buf)
                buf += adata
                args_e = len(buf)
            call_spans.append((id_s, id_e, name_s, name_e, args_s, args_e))
        spans["tool_calls"].append(call_spans)
    # content parts
    part_spans = []
    for part in msg.get("content") or []:
        kind = _part_kind(part)
        if kind in (0, 1):
            text = _enc(part.get("text") or part.get("think") or "")
        else:
            text = _part_dump(part)
        start = len(buf)
        buf += text
        part_spans.append((start, start + len(text), kind))
    spans["parts"].append(part_spans)


def _build_structure(history: list[dict]) -> tuple[bytes, bytes]:
    """Encode a message list into the packed KMB2 pair ``(history, structure)``.

    Delegates to :mod:`kimix_native._structure` (the one encoder): the legacy
    ``dict`` span bridge this function used to return is still accepted by every
    binding as the parity reference, but it is never built on a hot path - for
    750 messages it is ~1.2 MB of tuples and lists against 60 KB of packed
    tables.
    """
    return _structure.build(history)


# ---------------------------------------------------------------------------
# _compat: pure-Python mirrors of the reference algorithms
# ---------------------------------------------------------------------------

def _py_xxh32(data: bytes, seed: int = 0) -> int:
    """Canonical XXH32 (public domain, Yann Collet) - pure-Python reference
    mirror of xxhash.xxh32 (kept for fallback + parity checks)."""
    PRIME1 = 0x9E3779B1
    PRIME2 = 0x85EBCA77
    PRIME3 = 0xC2B2AE3D
    PRIME4 = 0x27D4EB2F
    PRIME5 = 0x165667B1
    MASK = 0xFFFFFFFF

    def rotl(x, r):
        return ((x << r) | (x >> (32 - r))) & MASK

    def xround(acc, inp):
        acc = (acc + inp * PRIME2) & MASK
        acc = rotl(acc, 13)
        acc = (acc * PRIME1) & MASK
        return acc

    n = len(data)
    p = 0
    if n >= 16:
        limit = n - 16
        v1 = (seed + PRIME1 + PRIME2) & MASK
        v2 = (seed + PRIME2) & MASK
        v3 = seed & MASK
        v4 = (seed - PRIME1) & MASK
        while p <= limit:
            v1 = xround(v1, int.from_bytes(data[p : p + 4], "little"))
            v2 = xround(v2, int.from_bytes(data[p + 4 : p + 8], "little"))
            v3 = xround(v3, int.from_bytes(data[p + 8 : p + 12], "little"))
            v4 = xround(v4, int.from_bytes(data[p + 12 : p + 16], "little"))
            p += 16
        h = (rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18)) & MASK
    else:
        h = (seed + PRIME5) & MASK
    h = (h + n) & MASK
    while p + 4 <= n:
        h = (h + int.from_bytes(data[p : p + 4], "little") * PRIME3) & MASK
        h = (rotl(h, 17) * PRIME4) & MASK
        p += 4
    while p < n:
        h = (h + data[p] * PRIME5) & MASK
        h = (rotl(h, 11) * PRIME1) & MASK
        p += 1
    h ^= h >> 15
    h = (h * PRIME2) & MASK
    h ^= h >> 13
    h = (h * PRIME3) & MASK
    h ^= h >> 16
    return h & MASK


def _compat_xxh32(data: bytes, seed: int = 0) -> int:
    """Canonical XXH32 via the xxhash package (bit-identical to _py_xxh32;
    the C implementation is ~100x faster on the line-hash hot path)."""
    try:
        import xxhash

        return xxhash.xxh32(data, seed).intdigest()
    except ImportError:  # pragma: no cover - xxhash is a declared dependency
        return _py_xxh32(data, seed)


def _compat_compute_line_hash(line_num: int, line: str, prev_hash: str | None) -> str:
    """Exact mirror of hash_line.py::compute_line_hash (41-69)."""
    if line.endswith("\r"):
        line = line[:-1]
    chars: list[str] = []
    has_significant = False
    for c in line:
        if not c.isspace():
            chars.append(c)
            if not has_significant and c.isalnum():
                has_significant = True
    if prev_hash is not None:
        seed = 0
        for c in prev_hash:
            seed = ((seed * 256) + ord(c)) & 0xFFFFFFFF
    elif has_significant:
        seed = HASH_SEED
    else:
        seed = line_num
    data = "".join(chars).encode("utf-8")
    h = _compat_xxh32(data, seed) & 0xFF
    return NIBBLE_STR[h >> 4] + NIBBLE_STR[h & 0x0F]


def _compat_compute_line_hashes(content: str) -> list[str]:
    """Mirror of the native kernel: split on '\n' ONLY (a trailing '\r' is
    stripped per line by _compat_compute_line_hash). str.splitlines() also
    splits on lone '\r', which would diverge from the kernel's line stream.
    """
    hashes: list[str] = []
    prev: str | None = None
    if not content:
        return hashes
    lines = content.split("\n")
    if lines and lines[-1] == "" and content.endswith("\n"):
        lines.pop()
    for i, line in enumerate(lines, 1):
        h = _compat_compute_line_hash(i, line, prev)
        hashes.append(h)
        prev = h
    return hashes


def _compat_find_in_file(content: str, needle: str, case_sensitive: bool) -> list[dict]:
    """Exact mirror of find_str.py::find_in_file (per-line, overlapping)."""
    results = []
    lines = content.splitlines(keepends=True)
    if not case_sensitive:
        search_lower = needle.lower()
    else:
        search_lower = needle
    for line_num, line in enumerate(lines, start=1):
        line_to_search = line if case_sensitive else line.lower()
        start = 0
        while True:
            idx = line_to_search.find(search_lower, start)
            if idx == -1:
                break
            results.append({
                "file": "",
                "line": line_num,
                "column": idx + 1,
                "content": line.rstrip("\n\r"),
            })
            start = idx + 1
    return results


def _compat_scan_lines(content: str, pattern: str, case_insensitive: bool) -> list[tuple[int, int, int]]:
    """backup_grep content-mode line scan with a literal-pattern matcher."""
    if not pattern:
        return []
    needle = pattern.lower() if case_insensitive else pattern
    hits: list[tuple[int, int, int]] = []
    start = 0
    line_index = 0
    n = len(content)
    while start < n:
        nl = content.find("\n", start)
        line_end = n if nl < 0 else nl
        line = content[start:line_end]
        test = line.lower() if case_insensitive else line
        if needle in test:
            hits.append((line_index, start, line_end - start))
        start = line_end + 1 if nl >= 0 else n
        line_index += 1
    return hits


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def line_hash(line: str | bytes, seed: int = 0) -> int:
    """xxh32(non-whitespace(line without trailing CR), seed) & 0xFF."""
    if isinstance(line, (bytes, bytearray)):
        data = bytes(line)
    else:
        data = str(line).encode("utf-8", "surrogatepass")
    if use_native("TOOLS") and _native is not None:
        return _native.tools.line_hash(data, seed)
    # _compat fallback replicates the kernel contract (CR strip + Unicode
    # whitespace filter + xxh32).
    text = data.decode("utf-8", "surrogatepass")
    if text.endswith("\r"):
        text = text[:-1]
    filtered = "".join(c for c in text if not c.isspace())
    return _compat_xxh32(filtered.encode("utf-8", "surrogatepass"), seed) & 0xFF


def line_hashes(content: str | bytes, seed: int = 0) -> list[int]:
    """Chained per-line hashes (ints 0..255) with reference seed semantics."""
    if isinstance(content, (bytes, bytearray)):
        data = bytes(content)
    else:
        data = str(content).encode("utf-8", "surrogatepass")
    if use_native("TOOLS") and _native is not None:
        return _native.tools.line_hashes(data, seed)
    text = data.decode("utf-8", "surrogatepass")
    return [NIBBLE_STR.index(h[0]) * 16 + NIBBLE_STR.index(h[1])
            for h in _compat_compute_line_hashes(text)]


def compute_line_hashes(content: str) -> list[str]:
    """Reference-shaped cumulative hashes (2-char nibble strings)."""
    if use_native("TOOLS") and _native is not None:
        data = content.encode("utf-8", "surrogatepass")
        hs = _native.tools.line_hashes(data, HASH_SEED)
        return [NIBBLE_STR[h >> 4] + NIBBLE_STR[h & 0x0F] for h in hs]
    return _compat_compute_line_hashes(content)


def find_in_file(
    content: str, needle: str, case_sensitive: bool = False, path: str = ""
) -> list[dict]:
    """Reference-shaped records {file, line, column, content} (1-based)."""
    if use_native("TOOLS") and _native is not None and content.isascii() and needle.isascii():
        data = content.encode("utf-8", "surrogatepass")
        ndata = needle.encode("utf-8", "surrogatepass")
        matches = _native.tools.find_in_file(data, ndata, not case_sensitive)
        lines = data.split(b"\n")
        if data.endswith(b"\n"):
            lines = lines[:-1]
        results = []
        for line_index, col, length in matches:
            line_bytes = lines[line_index] if line_index < len(lines) else b""
            results.append({
                "file": path,
                "line": line_index + 1,
                "column": col + 1,
                "content": line_bytes.rstrip(b"\n\r").decode("utf-8", "surrogatepass"),
            })
        return results
    compat = _compat_find_in_file(content, needle, case_sensitive)
    for rec in compat:
        rec["file"] = path
    return compat


def scan_lines(
    content: str | bytes, pattern: str | bytes, case_insensitive: bool = True
) -> list[tuple[int, int, int]]:
    """(line_index 0-based, byte_offset, line_len) for matching lines."""
    if isinstance(content, (bytes, bytearray)):
        cdata = bytes(content)
    else:
        cdata = str(content).encode("utf-8", "surrogatepass")
    if isinstance(pattern, (bytes, bytearray)):
        pdata = bytes(pattern)
    else:
        pdata = str(pattern).encode("utf-8", "surrogatepass")
    if use_native("TOOLS") and _native is not None and cdata.isascii() and pdata.isascii():
        return _native.tools.scan_lines(cdata, pdata, case_insensitive)
    text = cdata.decode("utf-8", "surrogatepass")
    pat = pdata.decode("utf-8", "surrogatepass")
    return _compat_scan_lines(text, pat, case_insensitive)


def scan_lines_cb(
    content: str | bytes, callback
) -> list[tuple[int, int, int]]:
    """Per-line matcher callback; offsets computed natively (regex stays in
    Python). callback(line_bytes, line_index) -> bool."""
    if _native is None:
        raise RuntimeError("scan_lines_cb requires the native extension")
    if isinstance(content, (bytes, bytearray)):
        data = bytes(content)
    else:
        data = str(content).encode("utf-8", "surrogatepass")
    return _native.tools.scan_lines_cb(data, callback)

# ---------------------------------------------------------------------------
# Security / shell-safety kernels (plan: commit 0582e09 "Study from hermes")
# ---------------------------------------------------------------------------
# The _compat_* mirrors below are VERBATIM copies of the reference algorithms
# (kimi-cli/src/kimi_cli/tools/security.py, kimi-cli/src/kimi_cli/tools/file/bash/safety.py,
# kimi-cli/src/kimi_cli/tools/file/bash/output_enhance.py,
# kimi-cli/src/kimi_cli/tools/background/utils.py, kimi-cli grep_local.py); only the
# names changed (_compat_ prefix).  The public functions gate on
# use_native("TOOLS") and route non-ASCII input to the mirrors.

_REDACTED = "[REDACTED]"

# JSON Web Tokens (header.payload.signature, header starts "eyJ").
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{6,}")
# PEM private keys (RSA / EC / OPENSSH / DSA / ENCRYPTED variants).
_PEM_RE = re.compile(
    r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----"
    r".*?"
    r"-----END (?:RSA |EC |OPENSSH |DSA |ENCRYPTED )?PRIVATE KEY-----",
    re.DOTALL,
)
# GitHub classic tokens (ghp_ / gho_ / ghu_ / ghr_ / ghs_) and PATs.
_GITHUB_TOKEN_RE = re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}")
_GITHUB_PAT_RE = re.compile(r"github_pat_[A-Za-z0-9_]{20,}")
# GitLab personal access tokens.
_GITLAB_TOKEN_RE = re.compile(r"glpat-[A-Za-z0-9_-]{15,}")
# AWS access key IDs.
_AWS_KEY_RE = re.compile(r"AKIA[0-9A-Z]{16}")
# Authorization / API key headers.
_AUTH_HEADER_RE = re.compile(
    r"(?i)(authorization|x-api-key|apikey|proxy-authorization)"
    r"\s*[:=]\s*(?:bearer\s+)?[^\s,;]+"
)
# URL userinfo (https://user:pass@host) — keep the scheme, mask credentials.
_URL_USERINFO_RE = re.compile(r"(?i)(https?://)[^/\s@]+@")
# password= / secret: / api_key= style assignments (min value length 6).
_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(password|passwd|secret|token|api[_-]?key|access[_-]?key)"
    r"\s*[=:]\s*(['\"]?)[^\s'\";]{6,}\2"
)
# JSON-style quoted credential assignments ("api_key": "secret").
_QUOTED_ASSIGNMENT_RE = re.compile(
    r"(?i)([\"'](?:password|passwd|secret|token|api[_-]?key|access[_-]?key)[\"']\s*:\s*)"
    r"([\"'])([^\"']+)\2"
)
# Generic high-entropy bearer tokens.
_BEARER_RE = re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{20,}")


def _compat_mask_userinfo(match) -> str:
    """Reference security.py::_mask_userinfo (104-105)."""
    return match.group(1) + _REDACTED + "@"


def _compat_redact_sensitive_output(output: str) -> str:
    """Exact mirror of security.py::redact_sensitive_output (108-127)."""
    if not output:
        return output
    output = _URL_USERINFO_RE.sub(_compat_mask_userinfo, output)
    output = _JWT_RE.sub(_REDACTED, output)
    output = _PEM_RE.sub(_REDACTED, output)
    output = _GITHUB_PAT_RE.sub(_REDACTED, output)
    output = _GITHUB_TOKEN_RE.sub(_REDACTED, output)
    output = _GITLAB_TOKEN_RE.sub(_REDACTED, output)
    output = _AWS_KEY_RE.sub(_REDACTED, output)
    output = _AUTH_HEADER_RE.sub(_REDACTED, output)
    output = _ASSIGNMENT_RE.sub(_REDACTED, output)
    output = _QUOTED_ASSIGNMENT_RE.sub(
        lambda m: m.group(1) + m.group(2) + _REDACTED + m.group(2), output
    )
    output = _BARE_API_KEY_RE.sub(_REDACTED, output)
    output = _BEARER_RE.sub(_REDACTED, output)
    return output


_BARE_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:sk-(?:ant-)?[A-Za-z0-9_-]{12,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,})(?![A-Za-z0-9_-])"
)


_SECRET_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL",
                      "AUTH", "DSN", "WEBHOOK", "CREDS", "BEARER", "APIKEY")
_SAFE_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "VIRTUAL_ENV", "SSH_AUTH_SOCK", "SSH_AGENT_PID",
    "SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY",
})
_SAFE_AUTH_PREFIXES = ("GIT_AUTHOR_", "GIT_COMMITTER_")


def _compat_has_url_credentials(value: str) -> bool:
    """Mirror of security.py::_has_url_credentials (all URLs, @ authority)."""
    cursor = 0
    while True:
        marker = value.find("://", cursor)
        if marker < 0:
            return False
        authority = re.split(r"[/?#\s]", value[marker + 3 :], 1)[0]
        if "@" in authority:
            return True
        cursor = marker + 3


def _compat_scrub_child_env(env: dict[str, str]) -> dict[str, str]:
    """Mirror of tools/security.py::scrub_child_env (secret-first scrub)."""
    if not env:
        return {}
    scrubbed: dict[str, str] = {}
    for name, value in env.items():
        upper = name.upper()
        if upper in _SAFE_ENV_EXACT or upper.startswith(_SAFE_AUTH_PREFIXES):
            scrubbed[name] = value
            continue
        if any(substring in upper for substring in _SECRET_SUBSTRINGS):
            continue
        if _compat_has_url_credentials(value):
            continue
        scrubbed[name] = value
    return scrubbed


_WORKDIR_ALLOWED = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 _.-\\/:~"
)


def _compat_validate_workdir(workdir: str | None) -> str | None:
    """Exact mirror of security.py::validate_workdir (139-151)."""
    if not workdir:
        return None
    for char in workdir:
        if char not in _WORKDIR_ALLOWED:
            return f"Invalid workdir: character {char!r} is not allowed."
    return None


def _compat_bounded_append(content: str, text: str, cap: int) -> tuple[str, bool]:
    """Mirror of background/utils.py::bounded_append (30-50) on the
    (content, text, cap) native contract: returns (new_content, truncated)."""
    buf = io.StringIO()
    buf.write(content)
    buf.write(text)
    if buf.tell() <= cap:
        return buf.getvalue(), False
    full = buf.getvalue()
    head_len = int(cap * 0.4)
    tail_len = cap - head_len
    head = full[:head_len]
    tail = full[-tail_len:] if tail_len else ""
    marker = f"\n[... (output truncated, keeping first {head_len} and last {tail_len} chars)]\n"
    return head + marker + tail, True


_LONG_RUNNING_PATTERNS = [
    r"\b(?:npm|pnpm|yarn|bun)\s+run\s+(?:dev|start|serve|watch)\b",
    r"\bnext\s+dev\b",
    r"\bvite\b",
    r"\bnodemon\b",
    r"\buvicorn\b",
    r"\bgunicorn\b",
    r"\bpython\s+-m\s+http\.server\b",
    r"\bdocker\s+compose\s+up\b",
    r"\bdocker-compose\s+up\b",
    r"&\s*$",
    r"\bnohup\b",
    r"\bsetsid\b",
]

_FG_BG_HINT = (
    "Long-running command detected; use `job_output` to wait for it or to stop it."
)


# Matches a regex ``\n`` escape (odd number of backslashes before ``n``).
# Even backslashes, e.g. ``\\n``, mean a literal backslash+n search.
_REGEX_NEWLINE_ESCAPE_RE = re.compile(r"(?<!\\)(?:\\\\)*\\n")


def _compat_pattern_has_regex_newline(pattern: str) -> bool:
    """Exact mirror of grep_local.py::_pattern_has_regex_newline (86-95)."""
    return "\n" in pattern or bool(_REGEX_NEWLINE_ESCAPE_RE.search(pattern))


def _compat_multiline_pattern(pattern: str) -> str:
    """Exact mirror of grep_local.py::_multiline_pattern (98-114)."""
    if "\n" not in pattern and not _REGEX_NEWLINE_ESCAPE_RE.search(pattern):
        return pattern
    # Normalize explicit CRLF in the pattern, then rewrite real newlines and
    # regex ``\n`` escapes to ``\r?\n``.  Lambdas keep the replacement text
    # literal (re.sub would otherwise interpret ``\r``/``\n`` escapes).
    p = pattern.replace("\r\n", "\n")
    p = _REGEX_NEWLINE_ESCAPE_RE.sub(lambda _m: r"\r?\n", p)
    return p.replace("\n", r"\r?\n")


def _compat_normalize_command_text(command: str) -> str:
    """Collapse horizontal whitespace but keep newlines as separators.

    A newline is a real command separator in shell scripts.  Collapsing it
    to a space (the old ``" ".join(command.split())``) let tokens from a
    later line leak into an earlier command's argument list — e.g. a
    multi-line script containing ``rm -rf "$base"`` on one line and a
    ``for x:`` header on a later line was blocked as
    ``Recursive delete of protected root/home ('f:')``.  Each line is
    whitespace-normalized independently and lines stay separated by ``\\n``.
    Single-line input is unchanged (``" ".join(command.split())``).
    """
    if not command:
        return ""
    text = command.replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in text:
        return " ".join(text.split())
    return "\n".join(" ".join(line.split()) for line in text.split("\n"))

def _compat_command_detection_variants(command: str) -> list[str]:
    """Produce deobfuscation variants of *command* used to defeat quoting tricks.

    Newlines are preserved as command separators (see
    :func:`_compat_normalize_command_text`) so a later line's tokens can
    never satisfy an earlier command's rule.
    """
    if not command or not command.strip():
        return []
    collapsed = _compat_normalize_command_text(command)
    deobfuscated = re.sub(r"[\\'\"]", "", collapsed).lower()
    lowered = collapsed.lower()
    variants: list[str] = []
    for variant in (collapsed, deobfuscated, lowered):
        if variant and variant not in variants:
            variants.append(variant)
    return variants or [collapsed]


def _compat_segment_tokens(text: str, start: int) -> list[str]:
    """Exact mirror of safety.py::_segment_tokens (49-57)."""
    tail = text[start:]
    tail = re.split(r";|\|\||&&|\||\n", tail, maxsplit=1)[0]
    return tail.split()


def _compat_looks_like_flag(token: str) -> bool:
    """Exact mirror of safety.py::_looks_like_flag (60-67)."""
    if token.startswith("-") and len(token) > 1:
        return True
    if token.startswith("/") and len(token) > 1 and token[1:].isalpha():
        return True
    return False


def _compat_collect_flags(tokens: list[str]) -> set[str]:
    """Exact mirror of safety.py::_collect_flags (70-86)."""
    flags: set[str] = set()
    for token in tokens:
        if not _compat_looks_like_flag(token):
            continue
        core = token.lstrip("-/")
        if not core:
            continue
        if "recursive" in core:
            flags.add("r")
        if "force" in core:
            flags.add("f")
        for char in core:
            if char in "rfsq":
                flags.add(char)
    return flags


def _compat_rm_target_is_protected(target: str) -> bool:
    """Exact mirror of safety.py::_rm_target_is_protected (89-107)."""
    t = target.strip().strip("\"'").lower()
    t = t.replace("${home}", "$home")
    if t.rstrip("/\\") in ("~", "$home"):
        return True
    # Windows drive root, optionally with trailing separator and/or glob.
    if re.match(r"^[a-z]:[\\/]?(?:[\\/]?\*)?$", t):
        return True
    if t.startswith("/"):
        parts = [p for p in t.split("/") if p not in ("", ".", "..")]
        if not parts or parts == ["*"]:
            return True
    return False


def _compat_detect_recursive_delete(text: str) -> str | None:
    """Exact mirror of safety.py::_detect_recursive_delete (110-126)."""
    for match in re.finditer(r"\b(rm|rmdir|del)(?:\.exe)?\b", text):
        command_word = match.group(1)
        tokens = _compat_segment_tokens(text, match.end())
        flags = _compat_collect_flags(tokens)
        if command_word == "rm" and not ({"r", "f"} & flags):
            continue
        if command_word == "rmdir" and not ({"r", "s"} & flags):
            continue
        if command_word == "del" and not ({"r", "f", "s"} & flags):
            continue
        targets = [t for t in tokens if not _compat_looks_like_flag(t)]
        for target in targets:
            if _compat_rm_target_is_protected(target):
                return f"Recursive delete of protected root/home (`{target}`)"
    return None


#: System power commands blocked by the hardline safety floor.
_POWER_COMMAND_NAMES = frozenset({"shutdown", "reboot", "poweroff", "halt"})

#: Prefix commands that still execute the command that follows them.
_POWER_COMMAND_WRAPPERS = frozenset({"sudo", "env", "exec", "nohup"})

#: Characters that, after a power command word (skipping whitespace), mean the
#: token is code or a path fragment rather than a bare command invocation
#: (``reboot()``, ``halt = None``, ``reboot.exe.bak`` ...).
_POWER_COMMAND_NON_BARE_FOLLOWERS = frozenset("=(.,:")

#: Degraded pipeline tiling is only trusted when the span cannot hold two
#: logical commands (same guard as ``shell_compat.native_flags``).
_POWER_DEGRADED_PIPELINE_FORBIDDEN = frozenset("\n;&|<>()")

#: Recursion bound for the power-command IR walk.
_POWER_COMMAND_MAX_DEPTH = 16


def _compat_power_command_word_name(word, source: str) -> str:
    """Return the lowercase executable stem of an IR command word."""
    raw = source[word.span.start : word.span.end]
    literal = getattr(word, "literal_value", None)
    candidate = literal if literal is not None else raw
    if not candidate:
        return ""
    stem = candidate.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if stem.endswith(".exe"):
        stem = stem[:-4]
    return stem


def _compat_power_command_is_bare(word, source: str) -> bool:
    """True when the command word is a bare command token (not code)."""
    end = word.span.end
    while end < len(source) and source[end] in " \t":
        end += 1
    if end >= len(source):
        return True
    return source[end] not in _POWER_COMMAND_NON_BARE_FOLLOWERS


def _compat_power_command_in_words(
    word, arguments, source: str
) -> str | None:
    """Return the power command name invoked by ``word arguments``.

    Simple executable wrappers (``sudo``/``env``/``exec``/``nohup``) are
    unwrapped with the shared shell-IR wrapper tables (option values, ``--``
    and ``env`` assignments are skipped), so ``sudo -u root reboot`` matches.
    """
    current = word
    rest = list(arguments or ())
    for _ in range(8):
        name = _compat_power_command_word_name(current, source)
        if name in _POWER_COMMAND_NAMES and _compat_power_command_is_bare(
            current, source
        ):
            return name
        if name not in _POWER_COMMAND_WRAPPERS or not rest:
            return None
        try:
            from .shell_compat.nested_shells import _skip_wrapper_prefix

            index = _skip_wrapper_prefix(name, rest, source)
        except Exception:  # pragma: no cover - never break the shell tool
            return None
        if index is None or index < 0 or index >= len(rest):
            return None
        current = rest[index]
        rest = rest[index + 1 :]
    return None


def _compat_is_array_literal_compound(node, source: str) -> bool:
    """True when a subshell-shaped COMPOUND directly follows ``=`` (array data)."""
    i = node.span.start - 1
    while i >= 0 and source[i] in " \t":
        i -= 1
    return i >= 0 and source[i] == "="


def _compat_power_command_in_node(node, source: str, depth: int) -> str | None:
    """Return the first power command invoked by *node*'s command contexts."""
    if depth > _POWER_COMMAND_MAX_DEPTH:
        return None
    from .shell_compat.models import NodeKind

    kind = node.kind
    if kind == NodeKind.COMMAND:
        command = node
        word = getattr(command, "command_word", None)
        if word is not None:
            hit = _compat_power_command_in_words(
                word, getattr(command, "arguments", ()) or (), source
            )
            if hit is not None:
                return hit
        # Runtime-reparsed quoted scripts (``bash -c '...'``, ``eval '...'``)
        # own a separate inner source string.
        for embedded in getattr(command, "embedded", ()) or ():
            inner = getattr(embedded, "inner", None)
            if inner is not None:
                hit = _compat_power_command_in_node(
                    inner, getattr(inner, "source", "") or source, depth + 1
                )
                if hit is not None:
                    return hit
        for expansion in getattr(command, "expansions", ()) or ():
            hit = _compat_power_command_in_node(expansion, source, depth + 1)
            if hit is not None:
                return hit
        return None
    if kind == NodeKind.EXPANSION:
        child = getattr(node, "child", None)
        if child is not None:
            return _compat_power_command_in_node(
                child, getattr(child, "source", "") or source, depth + 1
            )
        return None
    if kind == NodeKind.PIPELINE:
        commands = getattr(node, "commands", ()) or ()
        if commands and all(
            getattr(child, "kind", None) == NodeKind.WORD for child in commands
        ):
            span_text = source[node.span.start : node.span.end]
            if not any(
                ch in _POWER_DEGRADED_PIPELINE_FORBIDDEN for ch in span_text
            ):
                return _compat_power_command_in_words(
                    commands[0], list(commands[1:]), source
                )
            return None
        for child in commands:
            hit = _compat_power_command_in_node(child, source, depth + 1)
            if hit is not None:
                return hit
        return None
    if kind in (
        NodeKind.HEREDOC,
        NodeKind.RAW,
        NodeKind.WORD,
        NodeKind.REDIRECTION,
        NodeKind.OPERATOR,
        NodeKind.NEWLINE,
    ):
        # Heredoc bodies, comments and raw regions are data, not commands.
        return None
    for attr in ("children", "commands"):
        for child in getattr(node, attr, ()) or ():
            hit = _compat_power_command_in_node(child, source, depth + 1)
            if hit is not None:
                return hit
    if kind == NodeKind.COMPOUND:
        if _compat_is_array_literal_compound(node, source):
            return None
        for _part_name, part in getattr(node, "parts", ()) or ():
            hit = _compat_power_command_in_node(part, source, depth + 1)
            if hit is not None:
                return hit
    return None


def _compat_detect_power_command(command: str) -> tuple[bool, str | None]:
    """Detect ``shutdown``/``reboot``/``poweroff``/``halt`` in command position.

    Command-position aware: the tolerant shell IR from
    ``kimix_native.shell_compat`` segments commands on real operators outside
    quotes and heredoc bodies, so harmless code/data lines (``python - <<'PY'``
    containing ``reboot = True``, ``cat <<EOF`` bodies with ``shutdown -h now``,
    ``echo "a\\nshutdown -h now"``) never match while a real command after
    ``;``/``&&``/``||``/``|``/newline (also behind ``sudo``/``env``/``exec``/
    ``nohup``) does.  The word must be a bare command token: ``reboot()`` and
    ``halt = None`` are not invocations.
    """
    if not command:
        return False, None
    if not any(name in command.lower() for name in _POWER_COMMAND_NAMES):
        # Deobfuscated spellings (``r"eboot``) hide the literal word from the
        # cheap gate; check the quote/backslash-stripped text before skipping.
        stripped = re.sub(r"[\\'\"]", "", command).lower()
        if not any(name in stripped for name in _POWER_COMMAND_NAMES):
            return False, None
    try:
        from .shell_compat.models import NodeKind  # noqa: F401
        from .shell_compat.parser import parse
    except Exception:  # pragma: no cover - package half-installed
        return False, None
    try:
        script = parse(command)
        hit = _compat_power_command_in_node(script, command, 0)
    except Exception:  # pragma: no cover - never break the shell tool
        return False, None
    if hit is not None:
        return True, f"System `{hit}` command is blocked"
    return False, None


def _compat_detect_hardline_command(
    command: str, *, check_power: bool = True
) -> tuple[bool, str | None]:
    """Detect hardline patterns with newline-aware command separators."""
    if not command or not command.strip():
        return False, None
    text = _compat_normalize_command_text(command).lower()

    # 1. Recursive delete of root / home / Windows drive root.
    desc = _compat_detect_recursive_delete(text)
    if desc is not None:
        return True, desc

    # 2. Disk formatting (mkfs.* formats devices).
    if re.search(r"\bmkfs(?:\.\w+)?\b", text):
        return True, "Disk formatting command (`mkfs`) is blocked"

    # 3. dd writing to a raw device (of=/dev/sd*, nvme*, disk*, rdisk*).
    if re.search(r"\bdd\b", text) and re.search(
        r"\bof=/dev/(?:sd|nvme|disk|rdisk)[a-z0-9]*", text
    ):
        return True, "`dd` writing to a raw device is blocked"

    # 4. System power commands: shutdown / reboot / poweroff / halt.
    # Command-position aware (see _compat_detect_power_command).  The
    # deobfuscated variants in _compat_check_hardline_blocked pass
    # check_power=False: stripping quotes there would turn quoted multi-line
    # arguments into apparent commands.
    if check_power:
        blocked, power_desc = _compat_detect_power_command(command)
        if blocked:
            return True, power_desc

    # 5. Fork bomb: `:(){ :|:& };:`
    if re.search(r":\(\)\{", text) and re.search(r":\|:&", text):
        return True, "Fork bomb pattern detected"

    # 6. kill targeting PID 1 (or $PPID — kills the parent shell).
    for match in re.finditer(r"\bkill(?:\.exe)?\b", text):
        tokens = _compat_segment_tokens(text, match.end())
        targets = [t for t in tokens if not _compat_looks_like_flag(t)]
        for target in targets:
            if target == "1" or target == "$ppid":
                return True, "`kill` targeting PID 1 (or `$PPID`) is blocked"

    # 7. Windows: format <drive>: and del /f /s /q <drive>:\*.
    for match in re.finditer(r"\bformat(?:\.exe)?\b", text):
        tokens = _compat_segment_tokens(text, match.end())
        for target in tokens:
            if re.match(r"^[a-z]:[\\/]?$", target):
                return True, "Windows `format` on a drive is blocked"

    return False, None


def _compat_check_hardline_blocked(command: str) -> tuple[bool, str | None]:
    """Exact mirror of safety.py::check_hardline_blocked (182-193)."""
    for variant in _compat_command_detection_variants(command):
        blocked, desc = _compat_detect_hardline_command(variant, check_power=False)
        if blocked:
            return True, desc
    # The power-command rule runs once on the quote-preserving command text so
    # deobfuscation never turns quoted data / heredoc lines into commands.
    return _compat_detect_power_command(command)


def _compat_strip_quoted(text: str) -> str:
    """Exact mirror of safety.py::_strip_quoted (222-225)."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", " ", text)


def _compat_foreground_background_guidance(command: str) -> str | None:
    """Exact mirror of safety.py::foreground_background_guidance (228-241)."""
    if not command or not command.strip():
        return None
    stripped = _compat_strip_quoted(command)
    text = " ".join(stripped.split())
    if any(re.search(pattern, text) for pattern in _LONG_RUNNING_PATTERNS):
        return _FG_BG_HINT
    return None


_SEARCH_COMMANDS = frozenset({"grep", "egrep", "fgrep", "rg", "ag", "ack"})
_EXPECTED_ONE = {
    **dict.fromkeys(_SEARCH_COMMANDS, "no_match"),
    "diff": "files_differ", "colordiff": "files_differ",
    "test": "condition_false", "[": "condition_false",
    "find": "partial_find",
}
_EXPECTED_MEANINGS = {
    "no_match": "No matches found (not an error)",
    "files_differ": "Files differ (expected, not an error)",
    "condition_false": "Condition evaluated to false (expected, not an error)",
    "partial_find": "Some directories were inaccessible (partial results may still be valid)",
    "sigpipe": "SIGPIPE: an upstream pipeline stage was truncated (expected when piping to head/tail)",
}


def _exit_source(command: str, *, simple_only: bool = False) -> tuple[str, bool]:
    """Return an attributable program name and whether the result is a pipeline.

    Bash supplies only the final status. A skipped branch, a failed redirection
    or an upstream stage under pipefail can produce exactly the same status
    as the final program. Never infer a benign exit from that program alone.
    """
    from .shell_compat.lexer import TokenKind, lex

    source = command.strip()
    parsed = lex(source)
    if parsed.diagnostics:
        return "", False
    name = ""
    start = 0
    ambiguous = pipeline = False
    for token in parsed.tokens:
        if token.kind in (TokenKind.RAW, TokenKind.COMMENT):
            continue
        if token.kind == TokenKind.WORD:
            if not name:
                word = token.span.text(source)
                if re.match(r"[A-Za-z_][A-Za-z_0-9]*=", word):
                    continue
                if word in {
                    "exit", "exec", "return", "set", "if", "case", "for", "while", "until", "{",
                }:
                    return "", False
                if len(word) >= 2 and word[0] in {"'", '"'} and word[-1] == word[0]:
                    word = word[1:-1]
                name = word.rsplit("/", 1)[-1]
                if name.lower().endswith(".exe"):
                    name = name[:-4]
                if not name:
                    return "", False
            elif simple_only and token.span.text(source) in {"--help", "--version", "--files", "-V"}:
                return "", False
            continue
        if token.kind == TokenKind.REDIRECTION and token.text == "<<<" and name:
            continue
        if simple_only:
            return "", False
        if token.kind == TokenKind.NEWLINE and not name:
            continue  # continuation after &&, || or |
        if token.kind == TokenKind.NEWLINE or token.text == ";":
            ambiguous = pipeline = False
        elif token.text in ("&&", "||"):
            if pipeline:
                return "", False
            prefix = source[start:token.span.start].strip()
            guaranteed = ("true", ":") if token.text == "&&" else ("false",)
            ambiguous |= prefix not in guaranteed
        elif token.text in ("|", "|&"):
            if ambiguous and not pipeline:
                return "", False
            pipeline = True
            ambiguous |= name != "echo"
        else:
            return "", False  # grouping, redirection, background or unsupported syntax
        start = token.span.end
        name = ""
    return ("" if ambiguous else name), pipeline and bool(name)


def _compat_base_command_name(command: str) -> str:
    return _exit_source(command)[0]


def _compat_is_simple_search(command: str) -> bool:
    return _exit_source(command, simple_only=True)[0].lower() in _SEARCH_COMMANDS


def _compat_double_slash_flag_hint(command: str, name: str) -> str | None:
    """Hint for a doubled-slash flag passed to a native Windows tool.

    The Bash/Pwsh environments disable MSYS path conversion, so the classic
    Git Bash workaround spelling ``msiexec //a`` no longer collapses to
    ``/a``: it reaches the tool verbatim and is rejected as an invalid
    switch (msiexec classically exits 103 for an unparseable command line,
    or 1639 "invalid command line").  The command-time fixer rewrites the
    spelling automatically (``kimix_native.shell_compat.native_flags``);
    this hint explains the failure when the fixer did not run (e.g. the
    quoted or wrapped forms it deliberately passes through).
    """
    if "//" not in command:
        return None
    try:
        from kimix_native.shell_compat.native_flags import (
            _DOUBLE_SLASH_FLAG_RE,
            _NATIVE_SLASH_TOOLS,
        )
    except ImportError:  # pragma: no cover - package half-installed
        return None
    if name not in _NATIVE_SLASH_TOOLS:
        return None
    if not any(_DOUBLE_SLASH_FLAG_RE.match(tok) for tok in command.split()):
        return None
    return (
        f"A doubled-slash flag (`//x`) reached native Windows tool `{name}` "
        "verbatim: this shell disables MSYS path conversion, so `//x` is NOT "
        "collapsed to `/x` and the tool rejects it as an invalid switch. "
        "Use single-slash flags (`/x`)."
    )


def _compat_classify_exit(command: str, code: int | None) -> tuple[str | None, str | None]:
    """Return (expected reason, explanation) from the same parsed command."""
    if code is None or code == 0:
        return None, None
    name, pipeline = _exit_source(command)
    name = name.lower()
    reason = _EXPECTED_ONE.get(name) if code == 1 else None
    if code == 141 and pipeline:
        reason = "sigpipe"
    if reason:
        return reason, _EXPECTED_MEANINGS[reason]
    if "//" in command:
        hint = _compat_double_slash_flag_hint(command, name)
        if hint is not None:
            return None, hint

    if name == "curl":
        notes = {
            6: "Could not resolve host (DNS failure)",
            7: "Failed to connect to host",
            22: "HTTP error (server returned an error status)",
            28: "Connection timed out",
        }
        return None, notes.get(code)
    if name == "git" and code == 1:
        return None, "Non-zero exit (often normal — e.g. 'git diff' returns 1 when files differ)"
    return None, None


def _compat_interpret_exit_code(command: str, exit_code: int | None) -> str | None:
    return _compat_classify_exit(command, exit_code)[1]


def _compat_is_expected_exit(command: str, exit_code: int | None) -> bool:
    return _compat_classify_exit(command, exit_code)[0] is not None


def _compat_annotate_failure(output: str, command: str, exit_code: int | None) -> str | None:
    """Exact mirror of output_enhance.py::annotate_failure (78-114)."""
    if not output:
        return None
    sample = output[:4000]
    lowered = sample.lower()
    if (
        "command not found" in lowered
        or "not recognized as an internal or external command" in lowered
    ):
        return (
            "The command was not found. Check it is installed and on PATH "
            "(use `which <cmd>` / `Get-Command <cmd>`)."
        )
    if "no such file or directory" in lowered:
        return (
            "A file or directory referenced by the command does not exist. "
            "Verify the path with `read`."
        )
    module_match = re.search(
        r"modulenotfounderror:\s*no module named '([^']+)'", sample, re.IGNORECASE
    )
    if module_match:
        missing = module_match.group(1)
        return (
            f"Python module {missing} is missing. Install it "
            f"(e.g. `pip install {missing}`) or check the environment."
        )
    if "permission denied" in lowered:
        return "Permission denied. Check file permissions (ls -la) or ownership."
    return None


# ---------------------------------------------------------------------------
# Shell-level exit codes (Bash / PowerShell)
# ---------------------------------------------------------------------------
# Ground truth:
# * GNU Bash manual §3.7.5 "Exit Status": 126 = found but not executable,
#   127 = not found, 128+N = killed by signal N, builtins return 2 for
#   incorrect usage, and a syntax error exits non-zero (bash uses 2).
#   https://www.gnu.org/software/bash/manual/html_node/Exit-Status.html
# * PowerShell ``about_pwsh`` (-Command / -File): a parse error or a
#   script-terminating error exits 1; a native program's non-zero code is
#   flattened to 1 unless the script ends with ``exit $LASTEXITCODE`` (the
#   tool wrapper appends that).  An invalid pwsh command line exits 64.
#   https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_pwsh
# * Observed on 2026-11-04 (Git 2.54.0 / Bash 5.3.9, PowerShell 7.6.2) with
#   the tool's own wrapper: bash ``echo "`` -> 2, ``nosuchcmd`` -> 127,
#   ``./dir`` -> 126, ``kill -TERM $$`` -> 3840 (=15<<8, not 143), a child
#   killed by TERM -> 143, ``exit 300`` -> 44; pwsh parse/throw/not-found -> 1,
#   ``cmd /c exit 7`` -> 7, ``exit -1`` -> 4294967295, bad CLI argument -> 64.
# The compiled kernel predates these rules, so this helper is pure Python
# (same approach as the SIGPIPE / doubled-slash rules in output_enhance.py).
_BASH_SIGNALS = {
    1: "SIGHUP", 2: "SIGINT", 3: "SIGQUIT", 4: "SIGILL", 5: "SIGTRAP",
    6: "SIGABRT", 7: "SIGBUS", 8: "SIGFPE", 9: "SIGKILL", 10: "SIGUSR1",
    11: "SIGSEGV", 12: "SIGUSR2", 13: "SIGPIPE", 14: "SIGALRM", 15: "SIGTERM",
    16: "SIGSTKFLT", 17: "SIGCHLD", 18: "SIGCONT", 19: "SIGSTOP", 20: "SIGTSTP",
    21: "SIGTTIN", 22: "SIGTTOU", 23: "SIGURG", 24: "SIGXCPU", 25: "SIGXFSZ",
    26: "SIGVTALRM", 27: "SIGPROF", 28: "SIGWINCH", 29: "SIGIO", 30: "SIGPWR",
    31: "SIGSYS",
}

_BASH_SYNTAX_MARKERS = (
    # Distinctive bash parser messages (not a generic "syntax error" that a
    # compiler or linter may print before exiting 2 itself).
    "syntax error near unexpected token",
    "syntax error: unexpected end of file",
    "unexpected eof while looking for matching",
    "unexpected end of file from `",
)
_BASH_BUILTIN_MARKERS = (
    "too many arguments",
    "usage:",
    "invalid option",
    "numeric argument required",
    "can only `return'",
    "invalid shell option",
)

_PS_PARSE_MARKERS = (
    "parsererror",
    "unexpected token",
    "missing closing",
    "missing terminator",
)
_PS_NOTFOUND_MARKERS = (
    # PowerShell's own CommandNotFoundException wording.  The cmd.exe phrase
    # ("is not recognized as an internal or external command") is deliberately
    # absent: a `cmd /c ...` child prints it and exits 1, and that is cmd's
    # error, not PowerShell failing to resolve the command.
    "is not recognized as a name of a cmdlet",
    "commandnotfoundexception",
)
_PS_TERMINATING_MARKERS = (
    # The tool wraps the command in try/catch; the catch prints the error with
    # ``Write-Error:``.  This is deliberately narrower than a generic
    # "exception:" so a native program's own stack-trace text is not blamed on
    # PowerShell.
    "write-error:",
    "cannot find path",
)


#: Output markers that prove the program itself reported a usage/runtime error
#: and exited with its own code (128+N must not be read as a signal death).
_NON_SIGNAL_OUTPUT_MARKERS = (
    "fatal:",
    "usage:",
    "error:",
    "panic:",
    "traceback (most recent call last)",
)

#: Common native programs whose exit codes are ordinary statuses, never
#: POSIX signal deaths (``git`` exits 129 for usage errors, etc.).
_NATIVE_SIGNAL_EXEMPT_PROGRAMS = frozenset(
    {
        "git",
        "node",
        "npm",
        "npx",
        "yarn",
        "pnpm",
        "bun",
        "python",
        "python3",
        "py",
        "pip",
        "pip3",
        "uv",
        "pytest",
        "java",
        "javac",
        "mvn",
        "mvnw",
        "gradle",
        "gradlew",
        "dotnet",
        "go",
        "cargo",
        "rustc",
        "tsc",
        "jest",
        "vitest",
        "eslint",
        "prettier",
        "rg",
        "pwsh",
        "powershell",
    }
)


def _is_known_native_program(name: str) -> bool:
    """True when *name* is a known native CLI (not an MSYS/POSIX program)."""
    base = name.strip().lower()
    if not base:
        return False
    if base.endswith(".exe"):
        base = base[:-4]
    if base in _NATIVE_SIGNAL_EXEMPT_PROGRAMS:
        return True
    try:
        from .shell_compat.native_flags import _NATIVE_SLASH_TOOLS

        return base in _NATIVE_SLASH_TOOLS
    except ImportError:  # pragma: no cover - package half-installed
        return False


def _bash_exit_hint(
    code: int, sample: str, command: str = ""
) -> str | None:
    if code == 126:
        return (
            "Exit 126 is bash's own code, not the program's: the command was "
            "found but could not be executed (permission denied, a directory, "
            "a bad interpreter, or a bad executable format)."
        )
    if code == 127:
        if "unbound variable" in sample:
            return (
                "Exit 127 is bash's own code: an unset variable was expanded "
                "under `set -u` (nounset), so the shell aborted."
            )
        return (
            "Exit 127 is bash's own code, not the program's: the command was "
            "not found (or the script path does not exist)."
        )
    if code == 2:
        bash_prefixed = "bash:" in sample or "bash.exe:" in sample
        if bash_prefixed and any(marker in sample for marker in _BASH_SYNTAX_MARKERS):
            return (
                "Exit 2 is bash's own code: the shell rejected the command as a "
                "syntax error, so nothing ran. Check quotes, parentheses, and "
                "heredoc terminators."
            )
        if bash_prefixed and any(
            marker in sample for marker in _BASH_BUILTIN_MARKERS
        ):
            return (
                "Exit 2 is bash's own code: a shell builtin rejected the command "
                "(invalid usage or arguments), so the command did not run."
            )
        # A bare `exit 2` is a deliberate status: no hint without shell text.
        return None
    if 129 <= code <= 255 and 1 <= code - 128 <= 31:
        name = _BASH_SIGNALS.get(code - 128)
        if name is not None:
            # 128+N is only a signal death when the command is a POSIX/MSYS
            # program and its output does not show the program printing its own
            # error (``git diff -- src/`` outside a repo exits 129 and prints
            # ``warning: Not a git repository`` + ``usage: git diff`` — not a
            # SIGHUP death).
            if any(marker in sample for marker in _NON_SIGNAL_OUTPUT_MARKERS):
                return None
            if command:
                program, _pipeline = _exit_source(command)
                if _is_known_native_program(program):
                    return None
            return (
                f"Exit {code} = 128+{code - 128}: the process was killed by "
                f"{name}; it did not return this code itself."
            )
    # Git Bash quirk: a *top-level* shell killed by signal N is reported to the
    # Windows parent as N<<8 (3840 for SIGTERM), not as 128+N.
    if code % 256 == 0 and 1 <= code >> 8 <= 31:
        name = _BASH_SIGNALS.get(code >> 8)
        if name is not None:
            return (
                f"Exit {code} = {code >> 8}<<8: Git Bash reports a shell "
                f"terminated by {name} this way (not 128+{code >> 8}); the "
                "shell was killed rather than exiting with this code."
            )
    return None


def _pwsh_exit_hint(code: int, sample: str) -> str | None:
    if code == 64 and (
        "usage: pwsh" in sample or "cannot process the command" in sample
    ):
        return (
            "Exit 64 came from pwsh itself (EX_USAGE): PowerShell rejected its "
            "own command line, so the script never ran. This is an invocation "
            "problem, not a script failure."
        )
    if code in (-1, 0xFFFFFFFF):
        return (
            "Exit 4294967295 is the unsigned form of -1 (0xFFFFFFFF): the "
            "script called `exit -1` (or a native program returned -1); "
            "PowerShell exit codes are 32-bit, so this is not a crash."
        )
    if code != 1:
        return None
    if any(marker in sample for marker in _PS_PARSE_MARKERS):
        return (
            "Exit 1 is PowerShell's generic failure code: the command could not "
            "be parsed (ParserError), so nothing ran. Check quotes and parentheses."
        )
    if any(marker in sample for marker in _PS_NOTFOUND_MARKERS):
        return (
            "Exit 1 is PowerShell's generic failure code: it could not resolve "
            "the command name (CommandNotFoundException). Check the cmdlet/module "
            "name or PATH."
        )
    if any(marker in sample for marker in _PS_TERMINATING_MARKERS):
        return (
            "Exit 1 is PowerShell's generic failure code, not the failing "
            "command's own code: PowerShell reported an error (a terminating "
            "error, or a non-terminating error that left `$?` false). For a "
            "native program's code, end with `exit $LASTEXITCODE`."
        )
    # A bare exit 1 can be a deliberate exit or a native program's own code.
    return None


def _compat_shell_exit_hint(
    tool: str, command: str, exit_code: int | None, output: str
) -> str | None:
    """Explain an exit code produced by the shell itself, not the command."""
    if exit_code is None or exit_code == 0:
        return None
    sample = (output or "")[:4000].lower()
    if tool == "bash":
        return _bash_exit_hint(exit_code, sample, command)
    if tool in ("pwsh", "powershell"):
        return _pwsh_exit_hint(exit_code, sample)
    return None

    return None


# ---------------------------------------------------------------------------
# Public gated API (security / shell-safety kernels)
# ---------------------------------------------------------------------------

def redact_sensitive_output(output: str) -> str:
    """Mask credentials with ``[REDACTED]`` (10 chained redactions)."""
    if not output:
        return output
    if use_native("TOOLS") and _native is not None and output.isascii():
        return _native.tools.redact_sensitive_output(output)
    return _compat_redact_sensitive_output(output)


def scrub_child_env(env: dict[str, str]) -> dict[str, str]:
    """Copy of *env* with credential-looking variables removed (order kept)."""
    if use_native("TOOLS") and _native is not None and all(k.isascii() for k in env):
        return _native.tools.scrub_child_env(env)
    return _compat_scrub_child_env(env)


def validate_workdir(workdir: str | None) -> str | None:
    """SHIM-ONLY: None when *workdir* is safe, else the reference error message.
    Accepts any str (and None) natively -- pure string math."""
    if use_native("TOOLS") and _native is not None:
        return _native.tools.validate_workdir(workdir)
    return _compat_validate_workdir(workdir)


def bounded_append(content: str, text: str, cap: int) -> tuple[str, bool]:
    """Append *text* to *content*, bounding retained output to *cap* chars;
    returns (new_content, truncated).  Any str is fine natively."""
    if use_native("TOOLS") and _native is not None:
        return _native.tools.bounded_append(content, text, cap)
    return _compat_bounded_append(content, text, cap)


def command_detection_variants(command: str) -> list[str]:
    """Deobfuscation variants used to defeat quoting tricks (at most 3)."""
    # Multi-line scripts must be segmented on newlines in Python: the compiled
    # kernel collapses them to spaces and leaks a later line's tokens into an
    # earlier command's argument list (hardline false positives).
    if "\n" not in command and "\r" not in command:
        if use_native("TOOLS") and _native is not None and command.isascii():
            shell = _get_builtin_shell()
            if shell:
                return shell.command_detection_variants(command)
            return _native.tools.command_detection_variants(command)
    return _compat_command_detection_variants(command)


def _compat_native_power_verdict(
    command: str, blocked: bool, desc: str | None
) -> tuple[bool, str | None]:
    """Re-check a compiled-kernel power-command verdict in Python.

    The compiled hardline kernel only looks at the leading command word, so
    it blocks harmless code lines such as ``halt = None`` and misses real
    power commands behind separators/wrappers (``true; reboot``, ``sudo
    reboot``).  Every ``System `<name>` command is blocked`` verdict is
    therefore re-decided by the command-position-aware Python rule.
    """
    is_power_verdict = bool(
        blocked
        and desc
        and desc.startswith("System `")
        and desc.endswith("` command is blocked")
    )
    if blocked and not is_power_verdict:
        return blocked, desc
    return _compat_detect_power_command(command)


def detect_hardline_command(command: str) -> tuple[bool, str | None]:
    """(True, description) when *command* matches a hardline pattern."""
    if "\n" not in command and "\r" not in command:
        if use_native("TOOLS") and _native is not None and command.isascii():
            shell = _get_builtin_shell()
            if shell and hasattr(shell, "detect_hardline_command"):
                blocked, desc = shell.detect_hardline_command(command)
            else:
                blocked, desc = _native.tools.detect_hardline_command(command)
            return _compat_native_power_verdict(command, blocked, desc)
    return _compat_detect_hardline_command(command)


def check_hardline_blocked(command: str) -> tuple[bool, str | None]:
    """Single entry point: detector over every deobfuscation variant."""
    if "\n" not in command and "\r" not in command:
        if use_native("TOOLS") and _native is not None and command.isascii():
            shell = _get_builtin_shell()
            if shell:
                blocked, desc = shell.check_hardline_blocked(command)
            else:
                blocked, desc = _native.tools.check_hardline_blocked(command)
            return _compat_native_power_verdict(command, blocked, desc)
    return _compat_check_hardline_blocked(command)


def foreground_background_guidance(command: str) -> str | None:
    """Hint when *command* looks long-lived, else None (quotes ignored)."""
    if use_native("TOOLS") and _native is not None and command.isascii():
        shell = _get_builtin_shell()
        if shell:
            return shell.foreground_background_guidance(command)
        return _native.tools.foreground_background_guidance(command)
    return _compat_foreground_background_guidance(command)


def _exit_shell(command: str):
    # Older binaries take the last text segment even when the shell skipped
    # it. Require the attribution API before using any native exit kernels.
    if _native is not None and command.isascii() and use_native("TOOLS"):
        shell = _get_builtin_shell()
        if hasattr(shell, "classify_exit") and hasattr(shell, "is_simple_search"):
            return shell
    return None


def base_command_name(command: str) -> str:
    """Program responsible for the exit, or an empty string if ambiguous."""
    if _exit_shell(command) is not None:
        return _native.tools.base_command_name(command)
    return _compat_base_command_name(command)


def classify_exit(command: str, code: int | None) -> tuple[str | None, str | None]:
    """Return the expected reason and explanation from one command parse."""
    if not code:
        return None, None
    shell = _exit_shell(command)
    if shell is not None and -(1 << 63) <= code < (1 << 63):
        return shell.classify_exit(command, code)
    return _compat_classify_exit(command, code)


def is_simple_search(command: str) -> bool:
    """True for a standalone search whose 0/1 status can be asserted."""
    shell = _exit_shell(command)
    if shell is not None:
        return shell.is_simple_search(command)
    return _compat_is_simple_search(command)


def interpret_exit_code(command: str, exit_code: int | None) -> str | None:
    """Explain a non-zero exit code for well-known commands, else None."""
    return classify_exit(command, exit_code)[1]


def is_expected_exit(command: str, exit_code: int | None) -> bool:
    """True when *exit_code* is a normal, expected outcome for *command*."""
    return classify_exit(command, exit_code)[0] is not None


_LEGACY_MISSING_FILE_HINT = (
    "A file or directory referenced by the command does not exist. "
    "Verify the path with `glob`/`read`."
)
_MISSING_FILE_HINT = (
    "A file or directory referenced by the command does not exist. "
    "Verify the path with `read`."
)


def _normalize_annotate_failure_hint(hint: str | None) -> str | None:
    """Rewrite the removed ``glob`` tool hint from older native builds."""
    if hint == _LEGACY_MISSING_FILE_HINT:
        return _MISSING_FILE_HINT
    return hint


def annotate_failure(output: str, command: str, exit_code: int | None) -> str | None:
    """Single actionable hint for common failure signatures, else None."""
    if use_native("TOOLS") and _native is not None and output.isascii():
        shell = _get_builtin_shell()
        if shell:
            hint = shell.annotate_failure(output, command, exit_code)
        else:
            hint = _native.tools.annotate_failure(output, command, exit_code)
        return _normalize_annotate_failure_hint(hint)
    return _compat_annotate_failure(output, command, exit_code)


def pattern_has_regex_newline(pattern: str) -> bool:
    """True when a search regex tries to match a newline (literal or escape)."""
    if use_native("TOOLS") and _native is not None and pattern.isascii():
        return _native.tools.pattern_has_regex_newline(pattern)
    return _compat_pattern_has_regex_newline(pattern)


def multiline_pattern(pattern: str) -> str:
    """Rewrite newline constructs so the pattern also matches CRLF."""
    if use_native("TOOLS") and _native is not None and pattern.isascii():
        return _native.tools.multiline_pattern(pattern)
    return _compat_multiline_pattern(pattern)

# ---------------------------------------------------------------------------
# Plan 016: session export markdown builder.
# ---------------------------------------------------------------------------

NL = chr(10)


def _exp_shorten(text: str, width: int) -> str:
    """kimi_cli/utils/string.py::shorten (whitespace-normalize + truncate)."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    cut = width - 1  # placeholder "..." (U+2026)
    if cut <= 0:
        return text[:width]
    space = text.rfind(" ", 0, cut + 1)
    if space > 0:
        cut = space
    return text[:cut].rstrip() + chr(0x2026)


def _exp_part_md(part: dict, stringify: bool = False) -> str:
    ptype = part.get("type")
    if ptype == "text":
        return part.get("text", "")
    if ptype == "think":
        think = part.get("think", "")
        if stringify:
            return "[think]"
        if not think.strip():
            return ""
        return "<details><summary>Thinking</summary>" + NL + NL + think + NL + NL + "</details>"
    if ptype == "image_url":
        return "[image]"
    if ptype == "audio_url":
        if stringify:
            aid = (part.get("audio_url") or {}).get("id")
            return "[audio:" + str(aid) + "]" if aid else "[audio]"
        return "[audio]"
    if ptype == "video_url":
        return "[video]"
    return "[" + ptype + "]"


def _exp_message_stringify(msg: dict) -> str:
    return "".join(_exp_part_md(p, stringify=True) for p in (msg.get("content") or []))


def _exp_internal_user(msg: dict) -> bool:
    content = msg.get("content") or []
    if msg.get("role") != "user" or len(content) != 1:
        return False
    part = content[0]
    text = part.get("text", "") if part.get("type") == "text" else ""
    return (
        text.strip().startswith("<system>CHECKPOINT")
        or text.strip().startswith("<system-reminder>")
        or text.lstrip().startswith("<notification ")
    )


_EXP_HINT_KEYS = ("path", "file_path", "command", "query", "url", "name", "pattern")


def _loads(s: str | bytes):
    """orjson-fast parse (str or bytes); stdlib fallback keeps lone-surrogate
    parity."""
    try:
        return orjson.loads(s)
    except ValueError:
        return json.loads(s)


def _exp_extract_hint(args_json: str) -> str:
    try:
        parsed = _loads(args_json)
    except ValueError:
        return ""
    if not isinstance(parsed, dict):
        return ""
    for key in _EXP_HINT_KEYS:
        val = parsed.get(key)
        if isinstance(val, str) and val.strip():
            return _exp_shorten(val, 60)
    for val in parsed.values():
        if isinstance(val, str) and 0 < len(val) <= 80:
            return _exp_shorten(val, 60)
    return ""


def _exp_format_tool_call_md(tc: dict) -> str:
    args_raw = (tc.get("function") or {}).get("arguments") or "{}"
    hint = _exp_extract_hint(args_raw)
    title = "#### Tool Call: " + str((tc.get("function") or {}).get("name", ""))
    if hint:
        title += " (`" + hint + "`)"
    try:
        parsed = _loads(args_raw)
        args_formatted = _compat_indent2(parsed).decode("utf-8", "surrogatepass")
    except ValueError:
        args_formatted = args_raw
    return (title + NL + "<!-- call_id: " + str(tc.get("id", "")) + " -->"
            + NL + "```json" + NL + args_formatted + NL + "```")


def _exp_format_tool_result_md(msg: dict, tool_name: str, hint: str) -> str:
    call_id = msg.get("tool_call_id") or "unknown"
    result_parts = []
    for part in msg.get("content") or []:
        text = _exp_part_md(part)
        if text.strip():
            result_parts.append(text)
    result_text = NL.join(result_parts)
    summary = "Tool Result: " + str(tool_name)
    if hint:
        summary += " (`" + str(hint) + "`)"
    return ("<details><summary>" + summary + "</summary>" + NL + NL
            + "<!-- call_id: " + call_id + " -->" + NL
            + result_text + NL + NL + "</details>")


def _exp_group_turns(history: list) -> list:
    turns = []
    current = []
    for msg in history:
        if _exp_internal_user(msg):
            continue
        if msg.get("role") == "user" and current:
            turns.append(current)
            current = []
        current.append(msg)
    if current:
        turns.append(current)
    return turns


def _exp_format_turn_md(messages: list, turn_number: int) -> str:
    lines = ["## Turn " + str(turn_number), ""]
    tool_call_info = {}
    assistant_header_written = False
    for msg in messages:
        if _exp_internal_user(msg):
            continue
        if msg.get("role") == "user":
            lines.append("### User")
            lines.append("")
            for part in msg.get("content") or []:
                text = _exp_part_md(part)
                if text.strip():
                    lines.append(text)
                    lines.append("")
        elif msg.get("role") == "assistant":
            if not assistant_header_written:
                lines.append("### Assistant")
                lines.append("")
                assistant_header_written = True
            for part in msg.get("content") or []:
                text = _exp_part_md(part)
                if text.strip():
                    lines.append(text)
                    lines.append("")
            for tc in msg.get("tool_calls") or []:
                args_raw = (tc.get("function") or {}).get("arguments") or "{}"
                hint = _exp_extract_hint(args_raw)
                tool_call_info[tc.get("id", "")] = (
                    (tc.get("function") or {}).get("name", ""),
                    hint,
                )
                lines.append(_exp_format_tool_call_md(tc))
                lines.append("")
        elif msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id") or ""
            name, hint = tool_call_info.get(tc_id, ("unknown", ""))
            lines.append(_exp_format_tool_result_md(msg, name, hint))
            lines.append("")
        elif msg.get("role") in ("system", "developer"):
            lines.append("### " + str(msg.get("role")).capitalize())
            lines.append("")
            for part in msg.get("content") or []:
                text = _exp_part_md(part)
                if text.strip():
                    lines.append(text)
                    lines.append("")
    return NL.join(lines)


def _compat_build_export_markdown(history: list, opts: dict) -> bytes:
    token_count = int(opts.get("token_count", 0))
    lines = ["---",
             "session_id: " + str(opts.get("session_id", "")),
             "exported_at: " + str(opts.get("exported_at", "")),
             "work_dir: " + str(opts.get("work_dir", "")),
             "message_count: " + str(len(history)),
             "token_count: " + str(token_count),
             "---", "", "# Kimi Session Export", ""]

    turns = _exp_group_turns(history)

    topic = ""
    for msg in history:
        if msg.get("role") == "user" and not _exp_internal_user(msg):
            topic = _exp_shorten(_exp_message_stringify(msg), 80)
            break
    n_tool_calls = sum(len(m.get("tool_calls") or []) for m in history)

    comma_tokens = format(token_count, ",")
    overview = ["## Overview", "",
                ("- **Topic**: " + topic) if topic else "- **Topic**: (empty)",
                "- **Conversation**: " + str(len(turns)) + " turns | "
                + str(n_tool_calls) + " tool calls | " + comma_tokens + " tokens",
                "", "---"]
    lines.append(NL.join(overview))
    lines.append("")
    for idx, turn_messages in enumerate(turns):
        lines.append(_exp_format_turn_md(turn_messages, idx + 1))
    return NL.join(lines).encode("utf-8", "surrogatepass")


def build_export_markdown(history: list, opts: dict) -> bytes:
    """Full session export markdown (export.py build_export_markdown)."""
    if use_native("TOOLS") and _native is not None:
        history_bytes, structure = _build_structure(history)
        return bytes(
            _native.tools.build_export_markdown(history_bytes, structure, dict(opts))
        )
    return _compat_build_export_markdown(history, opts)


# ---------------------------------------------------------------------------
# Micro-compression kernels (plan 016)
# ---------------------------------------------------------------------------
# The _compat_* mirrors below are exact copies of the reference algorithms
# from kimi-cli/src/kimi_cli/tools/file/micro_compress.py (selected lossless
# / lightly-annotated stages).  The public functions gate through
# use_native("TOOLS") and route non-ASCII input to the mirrors.

_MAX_INTRA_LINE_UNIT = 2048
_MAX_INDENT_SCAN = 8192

_INTERNAL_SPACE_RUN = re.compile(r"(?<=\S) {3,}(?=\S)")
_LINENO_RE = re.compile(r"^\s*(\d+)\t")

# ANSI / OSC / DCS escape sequences (strip_control_noise).
_ANSI_CSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_OTHER = re.compile(r"\x1b[@-Z\\^_]")


# ---------------------------------------------------------------------------
# Micro-compression kernels (plan 016)
# ---------------------------------------------------------------------------
# The _compat_* mirrors below are exact copies of the reference algorithms
# from kimi-cli/src/kimi_cli/tools/file/micro_compress.py (selected lossless
# / lightly-annotated stages).  The public functions gate through
# use_native("TOOLS") and route non-ASCII input to the mirrors.

_MAX_INTRA_LINE_UNIT = 2048
_MAX_INDENT_SCAN = 8192

_INTERNAL_SPACE_RUN = re.compile(r"(?<=\S) {3,}(?=\S)")
_LINENO_RE = re.compile(r"^\s*(\d+)\t")

# ANSI / OSC / DCS escape sequences (strip_control_noise).
_ANSI_CSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_OSC = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
_ANSI_OTHER = re.compile(r"\x1b[@-Z\\^_]")


def _cfg_get(config, name: str, default):
    """Read a config field from a dataclass or a dict."""
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def _compat_compress_intra_line_dedup(line: str, threshold: int = 2000,
                                      max_unit: int = _MAX_INTRA_LINE_UNIT) -> str:
    """Exact mirror of micro_compress.py::_compress_repeating_unit, with the
    threshold / max-unit gate from intra_line_dedup so it is a drop-in
    per-line compressor."""
    if len(line) <= threshold:
        return line
    n = len(line)
    if n < 6:
        return line
    max_u = min(n // 3, max_unit)
    for p in range(1, max_u + 1):
        if n % p != 0:
            continue
        unit = line[:p]
        if unit * (n // p) == line:
            repeats = n // p
            elided = n - p
            marker = f" ×{repeats} [+{elided} chars elided]"
            if len(unit) + len(marker) < n:
                return f"{unit}{marker}"
            return line
    return line


def _compat_factor_common_indent(lines: list[str]) -> tuple[list[str], str]:
    """Exact mirror of micro_compress.py::_factor_common_indent.
    Returns (new_lines, common_prefix) where common_prefix is empty when no
    factor happened."""
    non_blank = [ln for ln in lines if ln.strip()]
    if len(non_blank) < 2:
        return lines, ""

    common = non_blank[0][:_MAX_INDENT_SCAN]
    for ln in non_blank[1:]:
        stripped = ln.lstrip(" \t")
        indent = ln[: len(ln) - len(stripped)][:_MAX_INDENT_SCAN]
        n = min(len(common), len(indent))
        i = 0
        while i < n and common[i] == indent[i]:
            i += 1
        common = common[:i]
        if not common:
            break

    if not common or len(common) < 4:
        return lines, ""

    prefix_len = len(common)
    new_lines = [
        (ln[prefix_len:] if ln.startswith(common) else ln) for ln in lines
    ]
    return [f"[common-indent: {prefix_len} cols removed]"] + new_lines, common


def _compat_compress_collapse_whitespace(text: str, kind: str = "log",
                                        config=None) -> str:
    """Exact mirror of micro_compress.py::collapse_whitespace."""
    lines = text.split("\n")

    # A2 — strip trailing whitespace
    if _cfg_get(config, "strip_trailing_ws", True):
        if kind == "code":
            lines = [ln.rstrip(" ") for ln in lines]
        else:
            lines = [ln.rstrip() for ln in lines]

    # A1 — collapse blank-line runs
    max_blanks = _cfg_get(config, "blank_line_collapse", 1)
    if max_blanks >= 0:
        collapsed: list[str] = []
        blank_run = 0
        for ln in lines:
            if ln.strip() == "":
                blank_run += 1
                if blank_run <= max_blanks:
                    collapsed.append("")
            else:
                blank_run = 0
                collapsed.append(ln)
        lines = collapsed

    # A3 — factor common indentation (non-code, non-lossless-only)
    if (
        _cfg_get(config, "common_indent_factor", True)
        and kind != "code"
        and not _cfg_get(config, "lossless_only", False)
    ):
        lines, _ = _compat_factor_common_indent(lines)

    # A4 — collapse internal space runs (prose/log only)
    if kind in ("prose", "log") and not _cfg_get(config, "lossless_only", False):
        lines = [_INTERNAL_SPACE_RUN.sub(" ", ln) for ln in lines]

    return "\n".join(lines)


def _compat_compress_renumber_lines(text: str) -> str:
    """Exact mirror of micro_compress.py::renumber_lines."""
    lines = text.split("\n")

    substantial = 0
    numbered = 0
    for ln in lines:
        if ln.strip() == "" or ln.startswith("[") or ln.startswith("…"):
            continue
        substantial += 1
        if _LINENO_RE.match(ln):
            numbered += 1

    if substantial == 0 or numbered < substantial:
        return text

    new_lines: list[str] = []
    for ln in lines:
        m = _LINENO_RE.match(ln)
        if m:
            num = int(m.group(1))
            rest = ln[m.end():]
            new_lines.append(f"{num}\t{rest}")
        else:
            new_lines.append(ln)
    return "\n".join(new_lines)


def _compat_compress_strip_control_noise(text: str) -> str:
    """Exact mirror of micro_compress.py::strip_control_noise."""
    text = _ANSI_CSI.sub("", text)
    text = _ANSI_OSC.sub("", text)
    text = _ANSI_OTHER.sub("", text)
    if "\r" in text:
        lines = text.split("\n")
        result: list[str] = []
        for ln in lines:
            if "\r" in ln:
                result.append(ln.rsplit("\r", 1)[-1])
            else:
                result.append(ln)
        text = "\n".join(result)
    return text


def compress_intra_line_dedup(text: str, threshold: int = 2000,
                              max_unit: int = _MAX_INTRA_LINE_UNIT) -> str:
    """Collapse a single very long line composed of a short repeating unit.

    Mirrors the behavior of micro_compress.py::intra_line_dedup for log-kind
    text with the default config (lossless_only=False, intra_line_dedup=True).
    Non-ASCII input routes to the pure-Python mirror.
    """
    if use_native("TOOLS") and _native is not None and text.isascii():
        return _native.tools.compress_intra_line_dedup(text, threshold, max_unit)

    if not text:
        return text
    lines = text.split("\n")
    changed = False
    new_lines: list[str] = []
    for ln in lines:
        compressed = _compat_compress_intra_line_dedup(ln, threshold, max_unit)
        if compressed is not ln:
            changed = True
        new_lines.append(compressed)
    return "\n".join(new_lines) if changed else text


def compress_collapse_whitespace(text: str, kind: str = "log",
                                  config=None) -> str:
    """Collapse redundant whitespace.

    Mirrors micro_compress.py::collapse_whitespace.  Non-ASCII input routes
    to the pure-Python mirror.
    """
    if use_native("TOOLS") and _native is not None and text.isascii():
        return _native.tools.compress_collapse_whitespace(
            text,
            kind,
            bool(_cfg_get(config, "lossless_only", False)),
            bool(_cfg_get(config, "strip_trailing_ws", True)),
            int(_cfg_get(config, "blank_line_collapse", 1)),
            bool(_cfg_get(config, "common_indent_factor", True)),
            bool(_cfg_get(config, "prefix_fold", True)),
        )
    return _compat_compress_collapse_whitespace(text, kind, config)


def compress_renumber_lines(text: str) -> str:
    """Compact fixed-width leading line numbers ("  42\\t" -> "42\\t").

    Mirrors micro_compress.py::renumber_lines.  Non-ASCII input routes to
    the pure-Python mirror.
    """
    if use_native("TOOLS") and _native is not None and text.isascii():
        return _native.tools.compress_renumber_lines(text)
    return _compat_compress_renumber_lines(text)


def compress_strip_control_noise(text: str) -> str:
    """Remove ANSI/OSC/DCS escape sequences and collapse CR progress-bar chains.

    Mirrors micro_compress.py::strip_control_noise.  Non-ASCII input routes
    to the pure-Python mirror.
    """
    if use_native("TOOLS") and _native is not None and text.isascii():
        return _native.tools.compress_strip_control_noise(text)
    return _compat_compress_strip_control_noise(text)


# ---------------------------------------------------------------------------
# Built-in tool kernels (runtime_py.builtin_tools.*)
# ---------------------------------------------------------------------------

# Cached access to the new built-in tool submodules.  These are populated
# lazily so the shim stays importable when an older runtime_py lacks them.
_builtin_shell = None
_builtin_file = None
_builtin_web = None


def _get_builtin_shell():
    global _builtin_shell
    if _builtin_shell is None and _native is not None:
        try:
            _builtin_shell = _native.builtin_tools.shell
        except AttributeError:
            _builtin_shell = False
    return _builtin_shell


def try_rewrite_with_rtk(
    command: str, binary_path: str, exclude_read: bool, pwsh: bool,
) -> tuple[str, bool] | None:
    """Use the compiled scanner after the caller confirms RTK is enabled and available."""
    if not command.isascii() or not binary_path.isascii() or not use_native("TOOLS"):
        return None
    rewrite = getattr(_get_builtin_shell(), "maybe_rewrite_shell_command_with_rtk", None)
    if rewrite is None:
        return None
    return rewrite(command, True, True, binary_path, exclude_read, pwsh)


# The 36 diagnostic keywords of kimi_cli/tools/common.py::_ERROR_KEYWORDS, in
# the reference order (the kernel asserts the same table).
_ERROR_KEYWORDS = (
    "error", "exception", "traceback", "failed", "failure",
    "fatal", "panic", "abort", "assertion", "undefined",
    "syntaxerror", "typeerror", "valueerror", "keyerror",
    "importerror", "modulenotfounderror", "attributeerror",
    "nameerror", "runtimeerror", "oserror", "ioerror",
    "zerodivisionerror", "indexerror", "memoryerror",
    "recursionerror", "unboundlocalerror", "referenceerror",
    "permission denied", "access denied", "not found",
    "cannot find", "does not exist", "no such file",
    "connection refused", "timeout", "unhandled",
)
_ERROR_PATTERN = _re.compile(
    r"\b(?:" + "|".join(_re.escape(k) for k in _ERROR_KEYWORDS) + r")\b",
    _re.IGNORECASE,
)


def _compat_find_error_line_index(output: str) -> int | None:
    """First 1-based line containing a diagnostic keyword, else None."""
    if _ERROR_PATTERN.search(output) is None:
        return None
    for index, line in enumerate(output.splitlines(), 1):
        if _ERROR_PATTERN.search(line) is not None:
            return index
    return None


def _compat_truncate_lines(
    output: str,
    max_lines: int,
    preserve_errors: bool = True,
    error_context_lines: int = 2,
) -> str:
    """kimi_cli/tools/common.py::_truncate_lines (head/tail fold)."""
    if not output or max_lines <= 0:
        return output
    lines = output.splitlines()
    n = len(lines)
    if n <= max_lines:
        return output
    head_n = max_lines // 2
    tail_n = max_lines - head_n - 1  # one line is reserved for the fold marker
    omitted = n - head_n - tail_n
    head = "\n".join(lines[:head_n])
    tail = "\n".join(lines[-tail_n:]) if tail_n > 0 else ""
    preserved: list[str] = []
    if preserve_errors:
        err_idx = _compat_find_error_line_index(output)
        if err_idx is not None:
            e = err_idx - 1
            omitted_lo = head_n
            omitted_hi = n - tail_n
            if omitted_lo <= e < omitted_hi:
                lo = max(omitted_lo, e - error_context_lines)
                hi = min(omitted_hi, e + error_context_lines + 1)
                preserved = lines[lo:hi]
    note = f" ({len(preserved)} error-context line(s) preserved)" if preserved else ""
    fold = f"\n\n[... {omitted} lines omitted{note} ...]\n\n"
    if preserved:
        return head + "\n" + "\n".join(preserved) + fold + tail
    if tail:
        return head + fold + tail
    return head + fold


def truncate_lines(
    output: str, max_lines: int, preserve_errors: bool = True, error_context_lines: int = 2
) -> str:
    """Fold output to max_lines while preserving error context."""
    shell = _get_builtin_shell()
    if shell and use_native("TOOLS") and output.isascii():
        return shell.truncate_lines(output, max_lines, preserve_errors, error_context_lines)
    return _compat_truncate_lines(output, max_lines, preserve_errors, error_context_lines)


def _get_builtin_file():
    global _builtin_file
    if _builtin_file is None and _native is not None:
        try:
            _builtin_file = _native.builtin_tools.file
        except AttributeError:
            _builtin_file = False
    return _builtin_file


def _compat_fnmatch_match(pattern: str, text: str, case_insensitive: bool = True) -> bool:
    """Mirror of CPython fnmatch (translate + full match), case optional."""
    if not pattern:
        return text == ""
    flags = _re.IGNORECASE if case_insensitive else 0
    return _re.fullmatch(_fnmatch.translate(pattern), text, flags) is not None


def fnmatch_match(pattern: str, text: str, case_insensitive: bool = True) -> bool:
    """Full-string fnmatch match (mirrors CPython fnmatch.fnmatchcase)."""
    file = _get_builtin_file()
    if file and use_native("TOOLS"):
        return file.fnmatch_match(pattern, text, case_insensitive)
    return _compat_fnmatch_match(pattern, text, case_insensitive)


def _compat_match_path_pattern(
    pattern: str, rel_path: str, case_insensitive: bool = True
) -> bool:
    """Segment-wise path glob: '*' and '?' never cross '/', '**' does."""
    pat_parts = [seg for seg in pattern.replace("\\", "/").split("/") if seg]
    path_parts = [seg for seg in rel_path.replace("\\", "/").split("/") if seg]

    def walk(pi: int, si: int) -> bool:
        while pi < len(pat_parts):
            segment = pat_parts[pi]
            if segment == "**":
                if pi + 1 == len(pat_parts):
                    return True
                return any(walk(pi + 1, k) for k in range(si, len(path_parts) + 1))
            if si >= len(path_parts):
                return False
            if not _compat_fnmatch_match(segment, path_parts[si], case_insensitive):
                return False
            pi += 1
            si += 1
        return si == len(path_parts)

    return walk(0, 0)


def match_path_pattern(pattern: str, rel_path: str, case_insensitive: bool = True) -> bool:
    """Parse a path glob pattern and match a relative path string."""
    file = _get_builtin_file()
    if file and use_native("TOOLS"):
        return file.match_path_pattern(pattern, rel_path, case_insensitive)
    return _compat_match_path_pattern(pattern, rel_path, case_insensitive)


def _compat_is_unsafe_recursive_pattern(pattern: str) -> bool:
    """kimi_cli/utils/gitignore.py (port of the kernel)."""
    normalized = pattern.replace("\\", "/").lstrip("./")
    parts = normalized.split("/")
    if "**" not in parts:
        return False
    return all(part in ("*", "**") for part in parts)


def is_unsafe_recursive_pattern(pattern: str) -> bool:
    """True for patterns like '**' / '**/*' that recursively match everything."""
    file = _get_builtin_file()
    if file and use_native("TOOLS"):
        return file.is_unsafe_recursive_pattern(pattern)
    return _compat_is_unsafe_recursive_pattern(pattern)

# ---------------------------------------------------------------------------
# C1: bounded background-job output ring
# ---------------------------------------------------------------------------
# The reference keeps an io.StringIO capped by bounded_append: every truncation
# does truncate(0) + write(whole new content), and every get_output() poll copies
# the whole buffer again (2 M chars per live job). OutputRing owns the bytes
# natively with the same head-40 %/marker/tail-60 % semantics in code points.


class OutputRing:
    """Native bounded output buffer (report C1)."""

    __slots__ = ("_r", "_compat")

    def __init__(self, cap_chars: int = 2_000_000, head_ratio: float = 0.4):
        self._r = (
            _native.tools.OutputRing(int(cap_chars), float(head_ratio))
            if (use_native("TOOLS") and _native is not None)
            else None
        )
        self._compat = _compat_OutputRing(int(cap_chars), float(head_ratio))

    def append(self, text: str) -> bool:
        if self._r is not None:
            return bool(self._r.append(_enc(text)))
        return self._compat.append(text)

    def snapshot(self) -> str:
        if self._r is not None:
            return _dec(self._r.snapshot())
        return self._compat.snapshot()

    def read(self, char_offset: int, max_chars: int) -> str:
        if self._r is not None:
            return _dec(self._r.read(int(char_offset), int(max_chars)))
        return self._compat.read(char_offset, max_chars)

    def char_count(self) -> int:
        return int(self._r.char_count()) if self._r is not None else self._compat.char_count()

    def byte_count(self) -> int:
        return int(self._r.byte_count()) if self._r is not None else self._compat.byte_count()

    def truncated(self) -> bool:
        return bool(self._r.truncated()) if self._r is not None else self._compat.truncated()

    def cap_chars(self) -> int:
        return int(self._r.cap_chars()) if self._r is not None else self._compat.cap_chars()

    def bytes_owned(self) -> int:
        return int(self._r.bytes_owned()) if self._r is not None else 0

    def clear(self) -> None:
        if self._r is not None:
            self._r.clear()
        self._compat.clear()

    def __len__(self) -> int:
        return self.char_count()


class _compat_OutputRing:
    """Pure-Python mirror of OutputRing (same marker text and slicing)."""

    __slots__ = ("_cap", "_head_len", "_tail_len", "_text", "_truncated")

    def __init__(self, cap_chars: int = 2_000_000, head_ratio: float = 0.4):
        self._cap = int(cap_chars)
        self._head_len = int(self._cap * head_ratio)
        self._tail_len = self._cap - self._head_len
        self._text = ""
        self._truncated = False

    def _marker(self) -> str:
        return (
            "\n[... (output truncated, keeping first "
            + str(self._head_len)
            + " and last "
            + str(self._tail_len)
            + " chars)]\n"
        )

    def append(self, text: str) -> bool:
        if not self._truncated and len(self._text) + len(text) <= self._cap:
            self._text += text
            return False
        full = self._text + text
        head = full[: self._head_len]
        tail = full[-self._tail_len:] if self._tail_len else ""
        self._text = head + self._marker() + tail
        self._truncated = True
        return True

    def snapshot(self) -> str:
        return self._text

    def read(self, char_offset: int, max_chars: int) -> str:
        return self._text[char_offset:char_offset + max_chars]

    def char_count(self) -> int:
        return len(self._text)

    def byte_count(self) -> int:
        return len(_enc(self._text))

    def truncated(self) -> bool:
        return self._truncated

    def cap_chars(self) -> int:
        return self._cap

    def clear(self) -> None:
        self._text = ""
        self._truncated = False


# ---------------------------------------------------------------------------
# Browser compact snapshot renderer
# (kimi_cli/tools/browser_use/backend.py::render_compact_snapshot)
# ---------------------------------------------------------------------------


def _compat_normalize_compact_role(detail: dict) -> str:
    tag = str(detail.get("tag") or "").lower()
    role = str(detail.get("role") or tag or "element").lower()
    if tag == "a" and role == "a":
        return "link"
    if tag == "textarea" or (tag == "input" and role in ("text", "email", "search", "url", "tel", "password", "number")):
        return "textbox"
    if tag == "select":
        return "combobox"
    return role


def _compat_render_compact_snapshot(
    *,
    elements: list,
    url: str,
    title: str,
    tab: int,
    tab_count: int,
    element_total: int,
    snapshot_id: str,
    console=None,
    network_failures=None,
) -> str:
    """Literal mirror of backend.py::render_compact_snapshot."""
    shown = len(elements)
    omitted = max(0, element_total - shown)
    omitted_note = f", {omitted} omitted" if omitted > 0 else ""
    header = (
        f"[tab {tab}/{tab_count}] {title} — {url} "
        f"(showing {shown}/{element_total}{omitted_note}; snapshot_id={snapshot_id})"
    )
    lines: list[str] = [header]
    for item in elements:
        idx = int(item.get("element", 0))
        role = _compat_normalize_compact_role(item)
        label = str(item.get("label") or "").replace("\n", " ").strip()
        if len(label) > 120:
            label = label[:117] + "..."
        attrs: list[str] = []
        if item.get("checked") is True:
            attrs.append("checked")
        elif item.get("checked") is False and role in ("checkbox", "radio", "switch"):
            attrs.append("unchecked")
        href = item.get("href")
        if isinstance(href, str) and href:
            attrs.append(f"href={href}")
        val = item.get("value")
        if isinstance(val, str) and val != "" and role not in ("checkbox", "radio", "button", "submit"):
            clipped_val = val if len(val) <= 80 else val[:77] + "..."
            attrs.append(f'value="{clipped_val}"')
        if "expanded" in item and item["expanded"] is not None:
            attrs.append(f"expanded={'true' if item['expanded'] else 'false'}")
        if item.get("selected") is True:
            attrs.append("selected")
        if item.get("required") is True:
            attrs.append("required")
        if item.get("readonly") is True:
            attrs.append("readonly")
        if item.get("disabled") is True:
            attrs.append("disabled")
        label_part = f' "{label}"' if label else ""
        attr_part = f" [{', '.join(attrs)}]" if attrs else ""
        lines.append(f"e{idx} {role}{label_part}{attr_part}")
    if console:
        lines.append(f"[console: {len(console)} recent message(s)]")
    if network_failures:
        lines.append(f"[network_failures: {len(network_failures)} recent failure(s)]")
    return "\n".join(lines)


def render_compact_snapshot(
    *,
    elements,
    url,
    title,
    tab,
    tab_count,
    element_total,
    snapshot_id,
    console=None,
    network_failures=None,
) -> str:
    """Compact browser snapshot (native; `_compat` fallback)."""
    fn = None
    if use_native("TOOLS") and _native is not None:
        fn = getattr(_native.tools, "render_compact_snapshot", None)
    if fn is not None:
        return str(fn(
            elements=elements,
            url=url,
            title=title,
            tab=tab,
            tab_count=tab_count,
            element_total=element_total,
            snapshot_id=snapshot_id,
            console=console,
            network_failures=network_failures,
        ))
    return _compat_render_compact_snapshot(
        elements=elements,
        url=url,
        title=title,
        tab=tab,
        tab_count=tab_count,
        element_total=element_total,
        snapshot_id=snapshot_id,
        console=console,
        network_failures=network_failures,
    )
