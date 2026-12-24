"""Pure-Python reference kernels and shared constants for RepoMem (kimix_native.memory fallback).

This module intentionally avoids importing kimix.* or kimi_cli.* so it stays usable
from the standalone kimix_native shim. C++ parity kernels in runtime_py.memory
implement byte-for-byte identical semantics.
"""

from __future__ import annotations

from typing import Any

import orjson
import regex as re
import xxhash

HASH_PREFIX = "xxh128:"
MAX_NGRAMS = 4096
SCHEMA_VERSION = 1


class RepomemError(Exception):
    """Base class for RepoMem errors."""

    code = "repomem_error"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.message = message
        self.details = dict(details)
        for _k, _v in details.items():
            setattr(self, _k, _v)


class NotAGitRepoError(RepomemError):
    code = "not_a_git_repo"


class ConflictError(RepomemError):
    code = "conflict"


class NotFoundError(RepomemError):
    code = "not_found"


class PermissionDeniedError(RepomemError):
    code = "permission_denied"


class ValidationError(RepomemError):
    code = "validation_error"


class LockedMemoryError(RepomemError):
    code = "locked_memory"


class CorruptDatabaseError(RepomemError):
    code = "corrupt_database"


ERROR_CLASSES: dict[str, type[RepomemError]] = {
    cls.code: cls
    for cls in (
        RepomemError,
        NotAGitRepoError,
        ConflictError,
        NotFoundError,
        PermissionDeniedError,
        ValidationError,
        LockedMemoryError,
        CorruptDatabaseError,
    )
}

KINDS = ("task_summary", "lesson", "experience", "pitfall", "decision", "fact")
LIFECYCLES = ("draft", "active", "superseded", "archived")
TRUST_LEVELS = ("human_verified", "test_verified", "agent_inferred", "untrusted_import")
ANCHOR_KINDS = ("range", "file", "path_glob", "symbol", "test_ref")
WATCH_SCOPES = ("range", "signature", "file", "path_glob")
ANCHOR_RELS = (
    "applies_to",
    "evidence_at",
    "demonstrated_by",
    "tested_by",
    "counterexample",
)
ANCHOR_ROLES = ("primary", "context", "example", "anti_example", "test")
ANCHOR_STRENGTHS = ("explicit", "symbol", "inferred")
LINK_RELS = ("supports", "contradicts", "supersedes", "related", "derived_from", "part_of")
FEEDBACK_SIGNALS = ("helpful", "misleading", "irrelevant", "test_failed")
HINT_LEVELS = (
    "H0_RELOCATED",
    "H1_CONTEXT",
    "H2_MODIFIED",
    "H3_MISSING",
    "H4_CONTRADICTED",
)
IMPACT_ACTIONS = (
    "keep",
    "rebind",
    "patch",
    "supersede",
    "archive",
    "delete",
    "defer",
)

WORD_BM25_WEIGHTS = (0.0, 8.0, 3.0, 1.0, 6.0, 5.0, 4.0)
RRF_K = 60.0
CHANNEL_WEIGHTS = {
    "bm25_word": 1.0,
    "bm25_ngram": 1.0,
    "symbol_path": 1.5,
    "vector": 1.0,
    "reverse_lookup": 2.0,
    "graph": 0.5,
}
CHANNEL_ORDER = (
    "bm25_word",
    "bm25_ngram",
    "symbol_path",
    "vector",
    "reverse_lookup",
    "graph",
)
FRESHNESS_FACTORS = {"fresh": 1.0, "unknown": 0.8, "drifted": 0.45, "broken": 0.0}

# DDL shared verbatim with C++ mem_store.cpp. Standalone FTS5 tables (not external
# content) keyed by deterministic rowid derived from memory_id (see fts_rowid()).
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
  snapshot_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('commit', 'worktree')),
  commit_sha TEXT,
  base_commit_sha TEXT,
  branch TEXT,
  worktree_id TEXT,
  tree_hash TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshot_files (
  snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
  path TEXT NOT NULL,
  content BLOB,
  PRIMARY KEY (snapshot_id, path)
);

CREATE TABLE IF NOT EXISTS task_runs (
  task_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  base_rev_id TEXT NOT NULL,
  result_rev_id TEXT,
  worktree_id TEXT,
  intent TEXT NOT NULL,
  outcome TEXT NOT NULL CHECK(outcome IN ('success', 'partial', 'failed', 'aborted')),
  verification_json TEXT NOT NULL DEFAULT '{}',
  diff_excerpt TEXT,
  trajectory_uri TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY,
  repo_scope TEXT NOT NULL,
  branch_scope TEXT NOT NULL DEFAULT '*',
  kind TEXT NOT NULL CHECK(kind IN ('task_summary','lesson','experience','pitfall','decision','fact')),
  title TEXT NOT NULL,
  trigger_text TEXT NOT NULL DEFAULT '',
  body_json TEXT NOT NULL,
  keywords_json TEXT NOT NULL DEFAULT '[]',
  scope_json TEXT NOT NULL DEFAULT '{}',
  lifecycle TEXT NOT NULL DEFAULT 'draft' CHECK(lifecycle IN ('draft','active','superseded','archived')),
  superseded_by TEXT REFERENCES memories(id) ON DELETE SET NULL,
  trust_level TEXT NOT NULL DEFAULT 'agent_inferred' CHECK(trust_level IN ('human_verified','test_verified','agent_inferred','untrusted_import')),
  locked_by_human INTEGER NOT NULL DEFAULT 0 CHECK(locked_by_human IN (0, 1)),
  importance REAL NOT NULL DEFAULT 0.5,
  version INTEGER NOT NULL DEFAULT 1,
  embed_model_id TEXT,
  embed_source_hash TEXT,
  created_by TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  last_verified_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_memories_scope_life
  ON memories(repo_scope, lifecycle, branch_scope, kind);
CREATE INDEX IF NOT EXISTS idx_memories_updated
  ON memories(updated_at DESC);

CREATE TABLE IF NOT EXISTS anchors (
  id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN ('range','file','path_glob','symbol','test_ref')),
  path TEXT,
  start_line INTEGER,
  end_line INTEGER,
  byte_start INTEGER,
  byte_end INTEGER,
  symbol_key TEXT,
  watch_scope TEXT NOT NULL DEFAULT 'range' CHECK(watch_scope IN ('range','signature','file','path_glob')),
  verified_rev_id TEXT NOT NULL,
  bound_blob_hash TEXT,
  bound_range_hash TEXT,
  bound_norm_hash TEXT,
  bound_sig_hash TEXT,
  code_excerpt_at_verified TEXT,
  version INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_anchors_repo_path ON anchors(repo_id, path);
CREATE INDEX IF NOT EXISTS idx_anchors_symbol ON anchors(repo_id, symbol_key);

CREATE TABLE IF NOT EXISTS memory_anchors (
  memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  anchor_id TEXT NOT NULL REFERENCES anchors(id) ON DELETE CASCADE,
  rel TEXT NOT NULL CHECK(rel IN ('applies_to','evidence_at','demonstrated_by','tested_by','counterexample')),
  role TEXT NOT NULL DEFAULT 'primary' CHECK(role IN ('primary','context','example','anti_example','test')),
  strength TEXT NOT NULL DEFAULT 'explicit' CHECK(strength IN ('explicit','symbol','inferred')),
  weight REAL NOT NULL DEFAULT 1.0,
  PRIMARY KEY (memory_id, anchor_id, rel, role)
);

CREATE INDEX IF NOT EXISTS idx_mem_anchors_anchor ON memory_anchors(anchor_id);

CREATE TABLE IF NOT EXISTS anchor_observations (
  anchor_id TEXT NOT NULL REFERENCES anchors(id) ON DELETE CASCADE,
  snapshot_id TEXT NOT NULL REFERENCES snapshots(snapshot_id) ON DELETE CASCADE,
  path TEXT,
  start_line INTEGER,
  end_line INTEGER,
  match_state TEXT NOT NULL CHECK(match_state IN ('unchanged','shifted','moved_candidate','partial','modified','deleted','ambiguous')),
  norm_hash TEXT,
  sig_hash TEXT,
  candidate_path TEXT,
  candidate_start_line INTEGER,
  candidate_end_line INTEGER,
  confidence REAL NOT NULL DEFAULT 1.0,
  observed_at TEXT NOT NULL,
  PRIMARY KEY (anchor_id, snapshot_id)
);

CREATE INDEX IF NOT EXISTS idx_obs_range
  ON anchor_observations(snapshot_id, path, start_line, end_line);

CREATE TABLE IF NOT EXISTS memory_links (
  src_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  dst_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  rel TEXT NOT NULL CHECK(rel IN ('supports','contradicts','supersedes','related','derived_from','part_of')),
  weight REAL NOT NULL DEFAULT 1.0,
  created_at TEXT NOT NULL,
  PRIMARY KEY (src_id, dst_id, rel),
  CHECK (src_id != dst_id)
);

CREATE INDEX IF NOT EXISTS idx_links_dst ON memory_links(dst_id, rel);

CREATE TABLE IF NOT EXISTS memory_events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id TEXT NOT NULL,
  version INTEGER NOT NULL,
  op TEXT NOT NULL CHECK(op IN ('create','patch','link','unlink','rebind','verify','archive','restore','delete','purge','import')),
  actor TEXT NOT NULL,
  reason TEXT,
  patch_json TEXT NOT NULL,
  idempotency_key TEXT UNIQUE,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_mem_ver ON memory_events(memory_id, version);

CREATE TABLE IF NOT EXISTS impact_batches (
  batch_id TEXT PRIMARY KEY,
  repo_id TEXT NOT NULL,
  base_rev_id TEXT NOT NULL,
  target_rev_id TEXT NOT NULL,
  policy_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','closed')),
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS impact_items (
  batch_id TEXT NOT NULL REFERENCES impact_batches(batch_id) ON DELETE CASCADE,
  memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  anchor_id TEXT NOT NULL REFERENCES anchors(id) ON DELETE CASCADE,
  hint_level TEXT NOT NULL CHECK(hint_level IN ('H0_RELOCATED','H1_CONTEXT','H2_MODIFIED','H3_MISSING','H4_CONTRADICTED')),
  facts_json TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','deferred','resolved','dismissed')),
  resolution_json TEXT,
  updated_at TEXT NOT NULL,
  PRIMARY KEY (batch_id, memory_id, anchor_id)
);

CREATE TABLE IF NOT EXISTS outbox (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  source_hash TEXT,
  payload_json TEXT NOT NULL DEFAULT '{}',
  attempts INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending','processing','done','failed')),
  last_error TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  memory_id TEXT NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
  task_id TEXT,
  signal TEXT NOT NULL CHECK(signal IN ('helpful','misleading','irrelevant','test_failed')),
  note TEXT NOT NULL DEFAULT '',
  actor TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_word USING fts5(
  memory_id UNINDEXED,
  title,
  trigger_text,
  body_text,
  keywords_text,
  identifier_tokens,
  path_symbol_text,
  tokenize = "unicode61 remove_diacritics 2",
  prefix = "2 3"
);

CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts_ngram USING fts5(
  memory_id UNINDEXED,
  ngram_tokens,
  tokenize = "unicode61"
);
"""


def canonical_json(value: Any) -> str:
    """Canonical UTF-8 JSON (sorted keys, compact separators, raw UTF-8)."""
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS).decode("utf-8")


def xxh128_hex(data: bytes) -> str:
    return xxhash.xxh128_hexdigest(data)


def hash_tag(hex_digest: str) -> str:
    return HASH_PREFIX + hex_digest


def blob_hash(data: bytes) -> str:
    return HASH_PREFIX + xxhash.xxh128_hexdigest(data)


def split_lines(text: str) -> list[str]:
    """Split on CRLF / LF / CR only (never on \v, \u2028, etc.)."""
    if not text:
        return []
    parts = re.split(r"\r\n|\r|\n", text)
    if text.endswith("\n") or text.endswith("\r"):
        parts.pop()
    return parts


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> list[str]:
    if start_line < 1 or end_line < start_line:
        raise ValidationError(
            f"Invalid line range [{start_line}, {end_line}]",
            start_line=start_line,
            end_line=end_line,
        )
    if start_line > len(lines):
        return []
    return lines[start_line - 1 : min(end_line, len(lines))]


def range_hash(text: str, start_line: int, end_line: int) -> str:
    lines = _slice_lines(split_lines(text), start_line, end_line)
    return blob_hash("\n".join(lines).encode("utf-8", "surrogatepass"))


def _expand_indent(line: str) -> tuple[str, str]:
    """Expand leading tabs to 4-space stops; return (expanded_lead, rest)."""
    col = 0
    idx = 0
    lead_parts: list[str] = []
    n = len(line)
    while idx < n:
        ch = line[idx]
        if ch == " ":
            lead_parts.append(" ")
            col += 1
            idx += 1
        elif ch == "\t":
            width = 4 - (col % 4)
            lead_parts.append(" " * width)
            col += width
            idx += 1
        else:
            break
    return "".join(lead_parts), line[idx:]


def norm_hash(text: str, start_line: int, end_line: int) -> str:
    raw_lines = _slice_lines(split_lines(text), start_line, end_line)
    stripped: list[tuple[str, str]] = []
    for line in raw_lines:
        cleaned = line.rstrip(" \t")
        stripped.append(_expand_indent(cleaned))
    start = 0
    end = len(stripped)
    while start < end and stripped[start][0] == "" and stripped[start][1] == "":
        start += 1
    while end > start and stripped[end - 1][0] == "" and stripped[end - 1][1] == "":
        end -= 1
    kept = stripped[start:end]
    if not kept:
        return blob_hash(b"")
    non_empty_indents = [len(lead) for lead, rest in kept if lead != "" or rest != ""]
    min_indent = min(non_empty_indents) if non_empty_indents else 0
    out: list[str] = []
    for lead, rest in kept:
        if lead == "" and rest == "":
            out.append("")
        else:
            out.append(lead[min_indent:] + rest)
    return blob_hash("\n".join(out).encode("utf-8", "surrogatepass"))


def embed_source_hash(
    title: str,
    trigger_text: str,
    symptom_or_goal: str,
    rule_or_approach: str,
    keywords: list[str],
    anchor_paths_symbols: list[str],
) -> str:
    raw = "\0".join(
        [
            title,
            trigger_text,
            symptom_or_goal,
            rule_or_approach,
            "\n".join(sorted(keywords)),
            "\n".join(sorted(anchor_paths_symbols)),
        ]
    )
    return blob_hash(raw.encode("utf-8", "surrogatepass"))


def fts_rowid(memory_id: str) -> int:
    """Deterministic positive signed-64 rowid from the first 16 hex chars of xxh128."""
    h = xxhash.xxh128_hexdigest(memory_id.encode("utf-8", "surrogatepass"))
    return int(h[:16], 16) & 0x7FFFFFFFFFFFFFFF


_IDENT_RUN_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+")


def _lower_ascii(s: str) -> str:
    return s.lower()


def identifier_tokens(text: str) -> list[str]:
    """Deterministic identifier splitter (original + snake/camel/digit sub-tokens)."""
    out: list[str] = []
    for m in _IDENT_RUN_RE.finditer(text):
        run = m.group(0)
        out.append(_lower_ascii(run))
        for part in run.split("_"):
            if not part:
                continue
            out.append(_lower_ascii(part))
            for sub in _CAMEL_RE.findall(part):
                out.append(_lower_ascii(sub))
    return out


def _is_sep_cp(cp: int) -> bool:
    # ASCII non-alphanumeric (incl. '_', spaces, punctuation) are separators.
    # Non-ASCII codepoints belong to runs so CJK and other scripts emit n-grams.
    if cp < 128:
        return not (48 <= cp <= 57 or 65 <= cp <= 90 or 97 <= cp <= 122)
    return False


def _ngrams_for_text(text: str, cap: int = MAX_NGRAMS) -> list[str]:
    lowered = text.lower()
    runs: list[list[str]] = []
    cur: list[str] = []
    for ch in lowered:
        cp = ord(ch)
        if _is_sep_cp(cp):
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append(ch)
    if cur:
        runs.append(cur)
    out: list[str] = []
    seen: set[str] = set()
    for run in runs:
        n = len(run)
        for size in (2, 3):
            if n < size:
                continue
            for i in range(n - size + 1):
                gram = "".join(run[i : i + size])
                if gram not in seen:
                    seen.add(gram)
                    out.append(gram)
                    if len(out) >= cap:
                        return out
    return out


def ngram_tokens(text: str) -> list[str]:
    return _ngrams_for_text(text)


def _word_query_terms(text: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    cur: list[str] = []
    for ch in text.lower():
        cp = ord(ch)
        if _is_sep_cp(cp):
            if cur:
                tok = "".join(cur)
                if tok not in seen:
                    seen.add(tok)
                    terms.append(tok)
                cur = []
        else:
            cur.append(ch)
    if cur:
        tok = "".join(cur)
        if tok not in seen:
            terms.append(tok)
    return terms[:32]


def build_word_match_query(query: str, keywords: list[str] | None = None) -> str:
    """Safe FTS5 MATCH expression of quoted OR terms (empty string when none)."""
    terms = _word_query_terms(query)
    for kw in keywords or []:
        for t in _word_query_terms(kw):
            if t not in terms:
                terms.append(t)
                if len(terms) >= 32:
                    break
    quoted = ['"' + t.replace('"', '""') + '"' for t in terms if t]
    return " OR ".join(quoted)


def build_ngram_match_query(query: str) -> tuple[str, str]:
    """Return (match_expr, like_fallback_query).

    If query (stripped) has fewer than 2 n-gram characters on any run (e.g. a single
    character '缓'), match_expr is '' and like_fallback_query carries the raw
    substring to search with LIKE. Otherwise match_expr is a quoted OR of n-grams.
    """
    q = query.strip()
    if not q:
        return "", ""
    grams = _ngrams_for_text(q, cap=32)
    if not grams:
        return "", q
    quoted = ['"' + g.replace('"', '""') + '"' for g in grams]
    return " OR ".join(quoted), ""


def like_pattern(query: str) -> str:
    esc = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{esc}%"


# ---------------------------------------------------------------------------
# Path normalization and glob matching
# ---------------------------------------------------------------------------

_RESERVED_WIN_NAMES = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def normalize_repo_path(path: str, *, allow_glob: bool = False) -> str:
    if not isinstance(path, str):
        raise ValidationError("path must be a string")
    p = path.replace("\\", "/").strip()
    while p.startswith("./"):
        p = p[2:]
    if not p or p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        raise ValidationError(f"Path must be repository-relative: {path!r}")
    parts = p.split("/")
    clean: list[str] = []
    for seg in parts:
        if seg in ("", "."):
            continue
        if seg == "..":
            raise ValidationError(f"Path traversal is not allowed: {path!r}")
        if not allow_glob and seg.lower().split(".")[0] in _RESERVED_WIN_NAMES:
            raise ValidationError(f"Reserved device filename not allowed: {seg!r}")
        clean.append(seg)
    if not clean:
        raise ValidationError(f"Empty repository path: {path!r}")
    return "/".join(clean)


def _glob_to_regex(pattern: str) -> str:
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                i += 2
                if i < n and pattern[i] == "/":
                    out.append("(?:.*/)?")
                    i += 1
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif ch == "?":
            out.append("[^/]")
        elif ch == "[":
            j = i + 1
            if j < n and pattern[j] in "!^":
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(r"\[")
            else:
                inner = pattern[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append("[" + inner.replace("\\", "\\\\") + "]")
                i = j
        else:
            out.append(re.escape(ch))
        i += 1
    return "^" + "".join(out) + "$"


_GLOB_CACHE: dict[str, Any] = {}


def path_glob_match(pattern: str, path: str) -> bool:
    norm_pat = pattern.replace("\\", "/").lstrip("./")
    norm_path = path.replace("\\", "/").lstrip("./")
    compiled = _GLOB_CACHE.get(norm_pat)
    if compiled is None:
        compiled = re.compile(_glob_to_regex(norm_pat))
        _GLOB_CACHE[norm_pat] = compiled
    return bool(compiled.match(norm_path))


# ---------------------------------------------------------------------------
# Secret redaction (deterministic rules mirrored byte-for-byte in C++)
# ---------------------------------------------------------------------------

_PEM_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.DOTALL,
)
_BEARER_RE = re.compile(r"\bBearer[ \t]+[A-Za-z0-9\-._~+/=]{12,}")
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_GH_RE = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})")
_AWS_RE = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_SLACK_RE = re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}")
_URL_CRED_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_ENV_RE = re.compile(
    r"((?:[A-Za-z0-9_]*(?:SECRET|TOKEN|PASSWORD|API_KEY|PRIVATE_KEY)[A-Za-z0-9_]*)[ \t]*=[ \t]*)(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\n#]+)",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    if not isinstance(text, str) or not text:
        return text if isinstance(text, str) else ""
    s = _PEM_RE.sub("[REDACTED:private_key]", text)
    s = _BEARER_RE.sub("Bearer [REDACTED:bearer]", s)
    s = _SK_RE.sub("[REDACTED:api_key]", s)
    s = _GH_RE.sub("[REDACTED:github_token]", s)
    s = _AWS_RE.sub("[REDACTED:aws_key]", s)
    s = _SLACK_RE.sub("[REDACTED:slack_token]", s)
    s = _URL_CRED_RE.sub(lambda m: m.group(1) + "[REDACTED:url_credentials]@", s)
    s = _ENV_RE.sub(lambda m: m.group(1) + "[REDACTED:env_secret]", s)
    return s


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, dict):
        return {k: redact_value(v) for k, v in value.items()}
    return value


# ---------------------------------------------------------------------------
# body_json validation & normalization
# ---------------------------------------------------------------------------


def normalize_body(kind: str, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ValidationError("body must be a JSON object")
    body = redact_value(body)
    if kind == "task_summary":
        goal = body.get("goal", "")
        if not isinstance(goal, str) or not goal.strip():
            raise ValidationError("task_summary requires non-empty string 'goal'")
        failed = body.get("failed_attempts") or []
        verif = body.get("verification") or []
        evidence = body.get("code_evidence") or []
        if not isinstance(failed, list) or not isinstance(verif, list) or not isinstance(evidence, list):
            raise ValidationError("failed_attempts, verification, code_evidence must be lists")
        constraints = body.get("constraints") or []
        if not isinstance(constraints, list):
            raise ValidationError("constraints must be a list of strings")
        return {
            "goal": goal,
            "constraints": [str(x) for x in constraints],
            "root_cause": str(body.get("root_cause") or ""),
            "approach": str(body.get("approach") or ""),
            "final_change_summary": str(body.get("final_change_summary") or ""),
            "failed_attempts": failed,
            "verification": verif,
            "code_evidence": [str(x) for x in evidence],
        }
    if kind in ("lesson", "experience", "pitfall"):
        when = body.get("when", "")
        rule = body.get("rule") or ""
        steps = body.get("steps") or []
        if not isinstance(when, str) or not when.strip():
            raise ValidationError(f"{kind} requires non-empty string 'when'")
        if (not isinstance(rule, str) or not rule.strip()) and not (
            isinstance(steps, list) and len(steps) > 0
        ):
            raise ValidationError(f"{kind} requires non-empty 'rule' or non-empty 'steps'")
        if not isinstance(steps, list):
            raise ValidationError("steps must be a list of strings")
        return {
            "when": when,
            "symptom": str(body.get("symptom") or ""),
            "rule": rule if isinstance(rule, str) else "",
            "steps": [str(x) for x in steps],
            "why": str(body.get("why") or ""),
            "dont": str(body.get("dont") or ""),
            "verify": str(body.get("verify") or ""),
            "not_applicable_when": str(body.get("not_applicable_when") or ""),
        }
    if kind in ("decision", "fact"):
        statement = body.get("statement", "")
        if not isinstance(statement, str) or not statement.strip():
            raise ValidationError(f"{kind} requires non-empty string 'statement'")
        alts = body.get("alternatives_rejected") or []
        if not isinstance(alts, list):
            raise ValidationError("alternatives_rejected must be a list of strings")
        return {
            "statement": statement,
            "rationale": str(body.get("rationale") or ""),
            "alternatives_rejected": [str(x) for x in alts],
            "not_applicable_when": str(body.get("not_applicable_when") or ""),
        }
    raise ValidationError(f"Unknown memory kind: {kind!r}")


def rule_preview_for(kind: str, body: dict[str, Any], limit: int = 200) -> str:
    if kind == "task_summary":
        text = str(body.get("goal") or "")
    elif kind in ("decision", "fact"):
        text = str(body.get("statement") or "")
    else:
        text = str(body.get("rule") or "")
        if not text and body.get("steps"):
            text = str(body["steps"][0])
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# Deterministic Myers diff & hunk-based line projection
# ---------------------------------------------------------------------------


def diff_hunks_from_texts(old_text: str, new_text: str) -> list[dict[str, int]]:
    """Compute 0-context unified-style change hunks using Myers diff.

    Each hunk: {old_start, old_len, new_start, new_len} with 1-based starts.
    For pure insertions (old_len == 0), old_start is the 1-based index of the old
    line immediately after the insertion point (so old lines < old_start are above).
    """
    a = split_lines(old_text)
    b = split_lines(new_text)
    n, m = len(a), len(b)
    if a == b:
        return []
    # Trim common prefix/suffix first to shrink the problem (deterministic).
    prefix = 0
    while prefix < n and prefix < m and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < n - prefix and suffix < m - prefix and a[n - 1 - suffix] == b[m - 1 - suffix]:
        suffix += 1
    sub_a = a[prefix : n - suffix]
    sub_b = b[prefix : m - suffix]
    ops = _myers_ops(sub_a, sub_b)
    # Convert ops to hunks over original coordinates.
    hunks: list[dict[str, int]] = []
    old_pos = prefix + 1  # 1-based current old line
    new_pos = prefix + 1
    i = 0
    while i < len(ops):
        op = ops[i]
        if op == "eq":
            old_pos += 1
            new_pos += 1
            i += 1
            continue
        os = old_pos
        ns = new_pos
        d = 0
        ins = 0
        while i < len(ops) and ops[i] != "eq":
            if ops[i] == "del":
                d += 1
                old_pos += 1
            else:
                ins += 1
                new_pos += 1
            i += 1
        hunks.append({"old_start": os, "old_len": d, "new_start": ns, "new_len": ins})
    return hunks


def _myers_ops(a: list[str], b: list[str]) -> list[str]:
    n, m = len(a), len(b)
    max_d = n + m
    if max_d == 0:
        return []
    size = 2 * max_d + 3
    offset = max_d + 1
    v = [0] * size
    trace: list[list[int]] = []
    for d in range(max_d + 1):
        for k in range(-d, d + 1, 2):
            if k == -d or (k != d and v[offset + k - 1] < v[offset + k + 1]):
                x = v[offset + k + 1]
            else:
                x = v[offset + k - 1] + 1
            y = x - k
            while x < n and y < m and a[x] == b[y]:
                x += 1
                y += 1
            v[offset + k] = x
            if x >= n and y >= m:
                trace.append(v[:])
                return _backtrack_myers(a, b, trace)
        trace.append(v[:])
    return []


def _backtrack_myers(a: list[str], b: list[str], trace: list[list[int]]) -> list[str]:
    ops: list[str] = []
    x = len(a)
    y = len(b)
    size = len(trace[0])
    offset = (size - 3) // 2 + 1
    for d in range(len(trace) - 1, 0, -1):
        v_prev = trace[d - 1]
        k = x - y
        if k == -d or (k != d and v_prev[offset + k - 1] < v_prev[offset + k + 1]):
            prev_k = k + 1
        else:
            prev_k = k - 1
        prev_x = v_prev[offset + prev_k]
        prev_y = prev_x - prev_k
        while x > prev_x and y > prev_y:
            ops.append("eq")
            x -= 1
            y -= 1
        if x == prev_x:
            ops.append("ins")
            y -= 1
        else:
            ops.append("del")
            x -= 1
    while x > 0 and y > 0:
        ops.append("eq")
        x -= 1
        y -= 1
    while x > 0:
        ops.append("del")
        x -= 1
    while y > 0:
        ops.append("ins")
        y -= 1
    ops.reverse()
    return ops


def map_span_lines(
    old_text: str,
    new_text: str,
    start_line: int,
    end_line: int,
    bound_norm_hash: str | None,
    bound_sig_hash: str | None = None,
    watch_scope: str = "range",
) -> dict[str, Any]:
    """Map a 1-based inclusive line span from old_text to new_text.

    Returns {start_line, end_line, match_state, norm_hash, overlap_lines,
    overlap_ratio} — pure computation, deterministic across Python and C++.
    """
    new_lines = split_lines(new_text)
    n_new = len(new_lines)
    old_len = max(0, end_line - start_line + 1)
    if not new_lines:
        return {
            "start_line": None,
            "end_line": None,
            "match_state": "deleted",
            "norm_hash": None,
            "overlap_lines": old_len,
            "overlap_ratio": 1.0 if old_len else 0.0,
        }
    hunks = diff_hunks_from_texts(old_text, new_text)
    overlap_lines = 0
    for h in hunks:
        os, d = h["old_start"], h["old_len"]
        if d <= 0:
            continue
        lo = max(start_line, os)
        hi = min(end_line, os + d - 1)
        if hi >= lo:
            overlap_lines += hi - lo + 1
    overlap_ratio = (overlap_lines / old_len) if old_len > 0 else 0.0

    delta = 0
    for h in hunks:
        if h["old_start"] + h["old_len"] <= start_line:
            delta += h["new_len"] - h["old_len"]

    cs = start_line + delta
    ce = end_line + delta
    # Clamp span to valid 1..n_new bounds while tracking if range vanished above EOF.
    cs_c = max(1, min(cs, n_new + 1))
    ce_c = max(cs_c, min(ce, n_new))

    def _norm_at(s: int, e: int) -> str | None:
        if s < 1 or e < s or s > n_new or e > n_new:
            return None
        return _norm_of_slice_lines(new_lines[s - 1 : e])

    obs_nh = _norm_at(cs_c, ce_c)
    watched_match = _watched_hash_matches(
        obs_nh, new_lines, cs_c, ce_c, bound_norm_hash, bound_sig_hash, watch_scope
    )

    if overlap_lines == 0:
        if watched_match:
            state = "unchanged" if delta == 0 else "shifted"
            return {
                "start_line": cs_c,
                "end_line": ce_c,
                "match_state": state,
                "norm_hash": obs_nh,
                "overlap_lines": overlap_lines,
                "overlap_ratio": overlap_ratio,
            }

    # Try local sliding window (+/-30 lines) for exact watched hash match.
    lo_w = max(1, cs_c - 30)
    hi_w = min(n_new, max(cs_c, ce_c) + 30)
    span_len = max(1, end_line - start_line + 1)
    found: list[tuple[int, int]] = []
    if watch_scope != "signature" and bound_norm_hash is not None and span_len >= 1:
        for s in range(lo_w, hi_w + 1):
            e = s + span_len - 1
            if e > n_new:
                break
            if _norm_at(s, e) == bound_norm_hash:
                found.append((s, e))
                if len(found) > 1:
                    break
    if len(found) > 1:
        s0, e0 = found[0]
        return {
            "start_line": s0,
            "end_line": e0,
            "match_state": "ambiguous",
            "norm_hash": bound_norm_hash,
            "overlap_lines": overlap_lines,
            "overlap_ratio": overlap_ratio,
        }
    if len(found) == 1:
        s0, e0 = found[0]
        state = "unchanged" if s0 == start_line and e0 == end_line else "shifted"
        return {
            "start_line": s0,
            "end_line": e0,
            "match_state": state,
            "norm_hash": bound_norm_hash,
            "overlap_lines": overlap_lines,
            "overlap_ratio": overlap_ratio,
        }

    if watched_match:
        return {
            "start_line": cs_c,
            "end_line": ce_c,
            "match_state": "unchanged" if delta == 0 and cs_c == start_line else "shifted",
            "norm_hash": obs_nh,
            "overlap_lines": overlap_lines,
            "overlap_ratio": overlap_ratio,
        }

    if cs_c > n_new:
        return {
            "start_line": None,
            "end_line": None,
            "match_state": "deleted",
            "norm_hash": None,
            "overlap_lines": overlap_lines,
            "overlap_ratio": overlap_ratio,
        }

    state = "partial" if 0 < overlap_lines < old_len else "modified"
    return {
        "start_line": cs_c,
        "end_line": min(ce_c, n_new) if ce_c >= cs_c else cs_c,
        "match_state": state,
        "norm_hash": obs_nh,
        "overlap_lines": overlap_lines,
        "overlap_ratio": overlap_ratio,
    }


def _norm_of_slice_lines(lines: list[str]) -> str:
    # Reuse norm_hash on exact slice by joining with \n (no trailing newline).
    joined = "\n".join(lines)
    return norm_hash(joined, 1, len(lines))


def _watched_hash_matches(
    obs_nh: str | None,
    new_lines: list[str],
    cs: int,
    ce: int,
    bound_nh: str | None,
    bound_sh: str | None,
    watch_scope: str,
) -> bool:
    if watch_scope == "signature":
        # Without an AST adapter sig_hash is None -> degrade to range comparison.
        return obs_nh is not None and obs_nh == bound_nh
    return obs_nh is not None and obs_nh == bound_nh


def jaccard_tokens(a: list[str], b: list[str]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 1.0
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def dice_bigrams(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if len(a) < 2 or len(b) < 2:
        return 0.0
    # Multiset bigram counts (deterministic integer math).
    from collections import Counter

    ca = Counter(a[i : i + 2] for i in range(len(a) - 1))
    cb = Counter(b[i : i + 2] for i in range(len(b) - 1))
    inter = sum((ca & cb).values())
    total = (len(a) - 1) + (len(b) - 1)
    return (2.0 * inter / total) if total else 0.0
