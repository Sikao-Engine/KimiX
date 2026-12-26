"""Strict C++ vs Python parity tests for RepoMem (KIMIX_NATIVE_MEMORY=1 vs 0).

Covers pure kernels (hash, norm, range, tokenize, FTS query, redaction, paths,
Myers diff and span mapping including WTF-8 lone surrogates), full Git-repository
service lifecycle, impact hints H0-H4 and dispositions, DB row/table equivalence
and cross-engine SQLite interoperability, plus a seeded 200+ operation fuzzer.
"""

from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import apsw
import pytest

_REPO = Path(__file__).resolve().parents[2]
_BIN = _REPO / "bin"
_NATIVE_FILE = "runtime_py.pyd" if sys.platform == "win32" else "runtime_py.so"


def _env(mem_mode: str, native_mode: str = "1") -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KIMIX_NATIVE")}
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO / "src"), str(_BIN), str(_REPO / "kimi-cli" / "src")])
    env["KIMIX_NATIVE"] = native_mode
    env["KIMIX_NATIVE_MEMORY"] = mem_mode
    env["KIMIX_NATIVE_PATH"] = str(_BIN)
    env["PYTHONIOENCODING"] = "utf-8"
    return env


@functools.lru_cache(maxsize=1)
def _native_memory_staged() -> bool:
    if not (_BIN / _NATIVE_FILE).is_file():
        return False
    p = subprocess.run(
        [sys.executable, "-c", "import runtime_py; assert hasattr(runtime_py, 'memory')"],
        env=_env("1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    return p.returncode == 0


pytestmark = pytest.mark.skipif(
    not _native_memory_staged(),
    reason="native runtime_py.memory is not staged in bin/",
)


def _run_script(script: str, work_dir: Path, env: dict[str, str], timeout: int = 300) -> dict:
    e = dict(env)
    e["_PARITY_WORK_DIR"] = str(work_dir)
    p = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(work_dir),
        env=e,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )
    if p.returncode != 0:
        raise AssertionError(f"subprocess failed ({p.returncode}):\n{p.stdout[-3000:]}\n{p.stderr[-4000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


_KERNEL_SCRIPT = r"""
import base64, json, sys
import kimix_native.memory as m
from kimix_native import _memory_compat as py

texts_b64 = [
    b"", b"a", b"a\n", b"a\r\nb\rc\n\n", b"  a \n\tb\t\n\n", b"\n\n\n",
    "缓存重试 αβγ".encode(), "def foo_barBaz(): pass # 注释🚀".encode(),
    b"\xef\xbf\xbd bad \xff\xfe bytes", b"x" * 10000,
]
norm_corpus = []
for raw in texts_b64:
    t = raw.decode("utf-8", errors="replace")
    for s, e in [(1, 1), (1, 3), (2, 5), (0, 2), (3, 1), (99, 100)]:
        row = []
        for fn in ("range_hash", "norm_hash"):
            try:
                row.append(getattr(m, fn)(t, s, e))
            except Exception as exc:
                row.append(["ERR", type(exc).__name__, getattr(exc, "code", None)])
        norm_corpus.append(row)

# Lone surrogate WTF-8 tolerance compared directly against reference Python impl.
surrogate_checks = []
for s in ["\ud800a\nb", "\ud800foo bar", "\ud800缓存", "\udc00\n"]:
    surrogate_checks.append([
        m.norm_hash(s, 1, 2) == py.norm_hash(s, 1, 2),
        m.range_hash(s, 1, 2) == py.range_hash(s, 1, 2),
        m.identifier_tokens(s) == py.identifier_tokens(s),
        m.ngram_tokens(s) == py.ngram_tokens(s),
    ])

tok_corpus = []
for s in ["foo_barBaz ERR_TIMEOUT SRC/foo.py", "缓存重试 abc", "", "αβγδε ΖΗΘ X123abc",
          "HTTPServerError", "snake_case_name camelCaseWord UPPER_CASE", "abc" * 2000]:
    tok_corpus.append([m.identifier_tokens(s), m.ngram_tokens(s)])
    for q in ("foo:bar", "C++", '"unclosed', "NOT OR *", "缓存", "缓", "a"):
        wq = m.build_word_match_query(q, ["kw1"])
        nq = m.build_ngram_match_query(q)
        tok_corpus.append([wq, list(nq), m.like_pattern(q)])

redact_cases = [
    "Authorization: Bearer abcdefghijklmnopqrstuvwxyz",
    "sk-abcdefghijklmnopqrstuv", "sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456",
    "ghp_abcdefghijklmnopqrstuvwxyz", "gho_1234567890abcdefghijklmnopqrst",
    "github_pat_11ABCDEFGHIJ_abcdefghijklmnopqrstuvwxyz123456",
    "AKIAIOSFODNN7EXAMPLE", "aws_secret_access_key = 'wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY'",
    "xoxb-123456789012-123456789012-abcdefghijklmnopqrstuvwx",
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA7\n-----END RSA PRIVATE KEY-----",
    "https://user:p%40ss@example.com/path", "postgres://admin:secretpw@localhost:5432/db",
    "API_KEY=supersecretvalue123", "SECRET_TOKEN='another_secret_val'", "PASSWORD=foo12345",
    "normal sentence with Bearer token word only", "sk-short", "monkey business",
    "email alice@example.com phone 555-0100", "多字节 key = value 测试",
]
redact_out = [m.redact_secrets(t) for t in redact_cases]

path_cases = []
for p, glob_ok in [("src\\a\\b.py", False), ("a/b/c.py", False), ("./x/./y.py", False), ("../up.py", False),
                   ("/abs.py", False), ("C:/win.py", False), ("NUL.txt", False), ("con", False), ("com1.py", False),
                   ("src/**/*.py", True), ("**/*.py", True), ("[abc].py", True), ("", False), ("a//b.py", False)]:
    try:
        path_cases.append(["ok", m.normalize_repo_path(p, glob_ok)])
    except Exception as exc:
        path_cases.append(["err", getattr(exc, "code", type(exc).__name__)])
globs = [["src/**/*.py", p] for p in ("src/a.py", "src/x/y/b.py", "other/a.py")] + [
    ["*.py", "a/b.py"], ["a?c.py", "abc.py"], ["[a-c].py", "b.py"], ["docs/**/guide.md", "docs/a/b/guide.md"]]
glob_out = [[g, p, m.path_glob_match(g, p)] for g, p in globs]

import random
rng = random.Random(1234)
diff_out = []
for _ in range(150):
    a_lines = [f"L{i % 7} val{rng.randint(0,5)}" for i in range(rng.randint(1, 25))]
    b_lines = list(a_lines)
    for _ in range(rng.randint(0, 5)):
        op = rng.choice(["ins", "del", "rep"])
        pos = rng.randint(0, len(b_lines))
        if op == "ins":
            b_lines[pos:pos] = ["NEW " + str(rng.randint(0, 99)) for _ in range(rng.randint(1, 3))]
        elif op == "del" and b_lines:
            del b_lines[min(pos, len(b_lines)-1)]
        elif op == "rep" and b_lines:
            b_lines[min(pos, len(b_lines)-1)] = "MOD " + str(rng.randint(0, 99))
    old_t, new_t = "\n".join(a_lines) + "\n", "\n".join(b_lines) + "\n"
    sl = rng.randint(1, max(1, len(a_lines)))
    el = min(len(a_lines), sl + rng.randint(0, 3))
    bnh = m.norm_hash(old_t, sl, max(sl, el)) if el >= sl and sl <= len(a_lines) else None
    hunks = m.diff_hunks_from_texts(old_t, new_t)
    span = m.map_span_lines(old_t, new_t, sl, max(sl, el), bnh, None, rng.choice(["range", "signature", "file"]))
    diff_out.append([hunks, span])

res = {
    "norm": norm_corpus,
    "surrogate_all_match": all(all(x) for x in surrogate_checks),
    "tokens": tok_corpus,
    "redact": redact_out,
    "paths": path_cases,
    "globs": glob_out,
    "diffs": diff_out,
}
print(json.dumps(res, ensure_ascii=True))
"""


_SCENARIO_SCRIPT = r"""
import json, os, subprocess, sys
from pathlib import Path
import apsw
from kimix.memory import open_repomem

work_dir = Path(os.environ["_PARITY_WORK_DIR"])
repo = work_dir / ("repo_" + os.environ["KIMIX_NATIVE_MEMORY"])
repo.mkdir(parents=True, exist_ok=True)

TS_RE_PAT = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)"
import re

_ID_MAP = {}
def _sub_auto(m):
    tok = m.group(0)
    if tok not in _ID_MAP:
        _ID_MAP[tok] = f"<AUTO_MEM_{len(_ID_MAP)}>"
    return _ID_MAP[tok]

def clean(x):
    if isinstance(x, (bytes, bytearray)):
        return ["__blob__", bytes(x).hex()]
    if isinstance(x, str):
        s = re.sub(TS_RE_PAT, "<TS>", x)
        s = re.sub(r"wt_[0-9a-f]{32}", "<WT>", s)
        return re.sub(r"mem_[0-9a-f]{32}", _sub_auto, s)
    if isinstance(x, float):
        return round(x, 12)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()
                if k not in ("worktree_id", "root", "db_path", "git_common_dir", "backend", "native_active")}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x

def git(*args, check=True):
    e = dict(os.environ)
    e["GIT_AUTHOR_DATE"] = "2024-03-04T05:06:07Z"
    e["GIT_COMMITTER_DATE"] = "2024-03-04T05:06:07Z"
    r = subprocess.run(["git", *args], cwd=repo, env=e, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {args}: {r.stderr}")
    return r.stdout.strip()

git("init", "-q", "-b", "main")
git("config", "user.email", "ut@example.com")
git("config", "user.name", "UT")
git("config", "core.autocrlf", "false")
(repo / "mod.py").write_bytes(
    b"def alpha():\n    x = 1\n    return x\n\ndef beta():\n    y = 2\n    return y\n\n"
    b"# \xe7\xbc\x93\xe5\xad\x98 cache note\nCACHE_TTL = 30\n"
)
(repo / "other.py").write_bytes(b"def gamma():\n    return 3\n")
git("add", ".")
git("commit", "-qm", "c1")
sha_c1 = git("rev-parse", "HEAD")
# Rename target for moved path tests later.

log = {}
def rec(name, fn):
    try:
        log[name] = clean(fn())
    except Exception as e:
        log[name] = {"__err__": type(e).__name__, "code": getattr(e, "code", None),
                     "message": str(e), "details": clean(getattr(e, "details", None))}

svc = open_repomem(repo, native=None, actor_role="human", actor="human:alice", allow_agent_hard_delete=True)
expected_backend = "cpp" if os.environ["KIMIX_NATIVE_MEMORY"] == "1" else "python"
assert svc.backend_name == expected_backend, f"expected {expected_backend}, got {svc.backend_name}"

try:
    rec("status", svc.status)
    rec("add_m1", lambda: svc.add(kind="lesson", id="m1", title="缓存过期导致分页重复 cursor", lifecycle="active",
        body={"when": "缓存 refresh", "rule": "同步调整边界", "why": "游标编码"}, importance=0.7,
        anchors=[{"id": "a1", "path": "mod.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}]))
    rec("add_m2", lambda: svc.add(kind="pitfall", id="m2", title="cursor encoding boundary bug ERR_PAGER", lifecycle="active",
        body={"when": "cursor encode", "rule": "check end page"}, keywords=["cursor", "ERR_PAGER"], trust_level="test_verified",
        anchors=[{"id": "a2", "path": "mod.py", "start_line": 5, "end_line": 7, "rel": "tested_by", "role": "test"}]))
    rec("add_ts", lambda: svc.add(kind="task_summary", id="ts1", title="Fixed cursor paging", lifecycle="active",
        body={"goal": "fix cursor", "approach": "adjust bound"},
        anchors=[{"id": "a3", "path": "mod.py", "start_line": 5, "end_line": 7, "rel": "evidence_at", "rev": "HEAD"}]))
    rec("add_glob", lambda: svc.add(kind="fact", id="m4", title="src python convention", lifecycle="active",
        body={"statement": "src layout"}, anchors=[{"id": "a4", "kind": "file", "path": "other.py", "rel": "applies_to"}]))
    rec("locked_add", lambda: svc.add(kind="fact", id="mlock", title="human locked fact", lifecycle="active",
        body={"statement": "immutable policy"}, locked_by_human=True))
    rec("agent_patch_locked", lambda: svc.patch("mlock", base_version=1, changes={"title": "agent override"}, actor_role="agent", actor="agent:bot"))
    rec("human_patch_locked", lambda: svc.patch("mlock", base_version=1, changes={"body": {"statement": "human updated"}}))

    # Idempotency and conflicts
    rec("idem_add_1", lambda: svc.add(kind="decision", id="m_idem", title="use sqlite", lifecycle="active",
        body={"statement": "sqlite chosen"}, idempotency_key="idem-x"))
    rec("idem_add_2", lambda: svc.add(kind="decision", id="m_idem", title="use sqlite", lifecycle="active",
        body={"statement": "sqlite chosen"}, idempotency_key="idem-x"))
    rec("dup_id_err", lambda: svc.add(kind="fact", id="m1", title="dup", body={"statement": "dup"}))
    rec("conflict_patch", lambda: svc.patch("m1", base_version=99, changes={"title": "nope"}))
    rec("get_missing", lambda: svc.get("nonexistent"))
    rec("self_link", lambda: svc.link("m1", dst_id="m1", rel="related"))
    rec("bad_rel", lambda: svc.link("m1", dst_id="m2", rel="bogus"))

    # Graph links + cycles
    rec("link12", lambda: svc.link("m1", dst_id="m2", rel="supports"))
    rec("link21", lambda: svc.link("m2", dst_id="m1", rel="related"))
    rec("link23", lambda: svc.link("m2", dst_id="ts1", rel="derived_from"))
    for depth in (1, 2, 3):
        rec(f"graph_{depth}", lambda d=depth: svc.related("m1", depth=d))
    rec("unlink12", lambda: svc.unlink("m1", dst_id="m2", rel="supports"))

    # Anchors on same memory via link
    rec("link_anchor", lambda: svc.link("m1", anchor={"path": "mod.py", "start_line": 5, "end_line": 6}, rel="applies_to", base_version=1))

    # Search: word, CJK 2-char, CJK 1-char, identifier, hostile queries, scope/budget
    for q in ["缓存", "缓", "cursor", "ERR_PAGER", "alpha", "foo:bar", "C++", '"unclosed', "NOT OR *"]:
        rec(f"search_{q}", lambda q=q: svc.search(q, top_k=10, lifecycles=["active", "draft"]))
    rec("search_draft_off", lambda: svc.search("缓存", top_k=10, lifecycles=["draft"]))
    rec("search_mode_hist", lambda: svc.search("cursor", mode="history", top_k=10, lifecycles=["active", "draft"]))
    rec("search_budget", lambda: svc.search("cursor", token_budget=40, top_k=10))
    rec("revlookup_1", lambda: svc.reverse_lookup("mod.py", 5, 7, context_lines=10, include_indirect=True))

    # Linked worktree shares common-dir DB and gets its own worktree_id
    wt_path = work_dir / f"wt_{os.environ['KIMIX_NATIVE_MEMORY']}"
    git("worktree", "add", "-q", "-b", "feature-wt", str(wt_path), "HEAD")
    wt_svc = open_repomem(wt_path, native=None, actor_role="human")
    try:
        rec("wt_backend", lambda: {"shares_repo_id": wt_svc.info.repo_id == svc.info.repo_id})
        rec("wt_sees_m1", lambda: wt_svc.get("m1", include_projection=False)["id"])
    finally:
        wt_svc.close()
    git("worktree", "remove", "--force", str(wt_path))

    # Dirty worktree: shift alpha by 2 lines, modify beta body -> H0 and H2 signals
    before_anc = svc.batch_get(["m1", "m2"])
    txt = (repo / "mod.py").read_bytes().decode("utf-8")
    dirty_txt = "# inserted A\n# inserted B\n" + txt.replace("    y = 2\n", "    y = 42\n")
    (repo / "mod.py").write_bytes(dirty_txt.encode("utf-8"))
    ev_dirty = svc.evaluate_change("HEAD", "worktree")
    rec("ev_dirty", lambda: ev_dirty)
    after_anc = svc.batch_get(["m1", "m2"])
    # Read-only impact evaluation must never advance bound hashes / verified_rev_id.
    def bound_sig(b):
        items = b.get("items") if isinstance(b, dict) and "items" in b else b
        out = []
        for m in items:
            for a in m.get("anchors", []):
                out.append((a["id"], a["verified_rev_id"], a["bound_norm_hash"], a["bound_blob_hash"], a["start_line"], a["end_line"]))
        return sorted(out)
    assert bound_sig(before_anc) == bound_sig(after_anc), "evaluate_code_change mutated bound anchors!"

    rec("revlookup_dirty", lambda: svc.reverse_lookup("mod.py", 8, 9, context_lines=4))
    rec("keep_m1_dirty", lambda: svc.keep("m1", base_version=svc.get("m1")["version"], rev="worktree", reason="relocated"))

    # File deletion -> H3_MISSING
    (repo / "other.py").unlink()
    rec("ev_with_deleted", lambda: svc.evaluate_change("HEAD", "worktree"))

    # Commit changes and evaluate commit range + resolve_impacts actions
    git("add", "-A")
    git("commit", "-qm", "c2")
    rec("ev_c1_c2", lambda: svc.evaluate_change("HEAD~1", "HEAD"))

    m2v = svc.get("m2")["version"]
    rec("resolve_mixed", lambda: svc.resolve_impacts([
        {"memory_id": "m1", "action": "keep", "base_version": svc.get("m1")["version"], "reason": "ok"},
        {"memory_id": "m2", "action": "rebind", "base_version": m2v,
         "updates": {"path": "mod.py", "start_line": 7, "end_line": 9}, "reason": "move"},
        {"memory_id": "m4", "action": "patch", "changes": {"body": {"statement": "patched via resolve"}}},
        {"memory_id": "mlock", "action": "defer", "reason": "later"},
        {"memory_id": "m_idem", "action": "archive"},
        {"memory_id": "m_idem", "action": "delete", "hard_delete": True, "confirmation_token": "bad"},
    ]))
    rec("rebind_bad_line", lambda: svc.rebind("m2", base_version=None, updates={"path": "mod.py", "start_line": 0, "end_line": 2}))

    # Feedback H4 signal
    rec("fb_helpful", lambda: svc.feedback("m1", "helpful", note="worked great"))
    rec("fb_misleading", lambda: svc.feedback("m2", "misleading", note="wrong"))
    rec("fb_bad_signal", lambda: svc.feedback("m1", "nonsense"))
    rec("search_after_fb", lambda: svc.search("cursor", top_k=10, lifecycles=["active", "draft"]))

    # Archive / restore idempotence, supersede, history/diff/rollback, purge_history
    rec("archive_m4", lambda: svc.archive("m4"))
    rec("archive_m4_again", lambda: svc.archive("m4"))
    rec("restore_m4", lambda: svc.restore("m4"))
    rec("supersede", lambda: svc.supersede("m4", base_version=svc.get("m4")["version"],
        new_memory={"id": "m4_new", "kind": "fact", "title": "src layout v2", "body": {"statement": "src layout v2"}, "lifecycle": "active"}))
    rec("superseded_search", lambda: svc.search("src layout", top_k=10))
    rec("history_m1", lambda: svc.history("m1"))
    rec("diff_m1", lambda: svc.diff("m1", 1, 2))
    rec("rollback_m1", lambda: svc.rollback("m1", base_version=svc.get("m1")["version"], target_version=1, reason="revert"))
    rec("purge_history", lambda: svc.purge_history("mlock", reason="secret removal"))

    # Export / import JSONL & Markdown, dry run & conflict validation
    exp = svc.export_jsonl(ids=["m1", "m2"])
    exp_md = svc.export_markdown(ids=["m1"])
    rec("import_jsonl_dry", lambda: svc.import_jsonl(exp, dry_run=True))
    rec("import_jsonl_conflict", lambda: svc.import_jsonl(exp, allow_update=False))
    rec("import_md_dry", lambda: svc.import_markdown(exp_md, dry_run=True))

    # Hard delete permissions and zero ghost FTS hits
    svc.add(kind="fact", id="ghost1", title="uniquephantomtokenxyz", lifecycle="active", body={"statement": "uniquephantomtokenxyz"})
    pv = svc.delete_preview(ids=["ghost1"])
    rec("agent_hard_del_denied", lambda: svc.delete(["ghost1"], pv["confirmation_token"], actor_role="agent", actor="agent:bot"))
    tok = svc.delete_preview(ids=["ghost1"])["confirmation_token"]
    rec("agent_hard_del_allow_flag", lambda: svc.delete(["ghost1"], tok, actor_role="agent", actor="agent:bot"))
    svc.add(kind="fact", id="ghost2", title="uniquephantomtokenxyz", lifecycle="active", body={"statement": "uniquephantomtokenxyz"})
    tok2 = svc.delete_preview(ids=["ghost2"])["confirmation_token"]
    rec("human_hard_del", lambda: svc.delete(["ghost2"], tok2, actor_role="human"))
    rec("ghost_search_after_del", lambda: svc.search("uniquephantomtokenxyz", top_k=10, lifecycles=["active", "archived"]))

    rec("task_run", lambda: svc.record_task_run(task_id="tr1", base_rev_id="HEAD~1", result_rev_id="HEAD",
        intent="fix pager", outcome="success", verification={"exit_code": 0}, diff_excerpt="@@"))
    rec("task_run_bad", lambda: svc.record_task_run(task_id="tr2", base_rev_id="HEAD", result_rev_id=None,
        intent="x", outcome="bogus"))
    rec("get_tr1", lambda: svc.get_task_run("tr1"))
    rec("rebuild_fts", lambda: svc.rebuild_fts())
    rec("gc_obs", lambda: svc.gc_obs(1))
finally:
    svc.close()

# Inspect final DB via APSW read connection.
db_file = repo / ".git" / "repomem" / "memory.db"
con = apsw.Connection(str(db_file))
tables = [r[0] for r in con.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
    if not r[0].endswith(("_data", "_idx", "_content", "_docsize", "_config"))]
db_rows = {}
for t in tables:
    q = f"SELECT * FROM {t}" + (" ORDER BY seq" if t == "memory_events" else "")
    vals = [clean(list(r)) for r in con.execute(q).fetchall()]
    if t != "memory_events":
        vals.sort(key=repr)
    db_rows[t] = vals
integrity = con.execute("PRAGMA integrity_check").fetchall()
fk = con.execute("PRAGMA foreign_key_check").fetchall()
# user_version and DDL list parity
uv = con.execute("PRAGMA user_version").fetchall()
ddl = con.execute("SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name").fetchall()
con.close()

res = {"log": log, "db": db_rows, "integrity": integrity, "fk": fk, "user_version": uv, "ddl": clean(ddl)}
print(json.dumps(res, ensure_ascii=True))
"""


def test_kernel_corpus_parity(tmp_path: Path) -> None:
    py_res = _run_script(_KERNEL_SCRIPT, tmp_path, _env("0"))
    cpp_res = _run_script(_KERNEL_SCRIPT, tmp_path, _env("1"))
    assert py_res["surrogate_all_match"] is True
    assert cpp_res["surrogate_all_match"] is True
    assert py_res == cpp_res
    assert py_res["redact"][0] != "Authorization: Bearer abcdefghijklmnopqrstuvwxyz"
    assert py_res["paths"][3][0] == "err"  # traversal rejected


def test_service_scenario_parity(tmp_path: Path) -> None:
    py_res = _run_script(_SCENARIO_SCRIPT, tmp_path, _env("0"), timeout=300)
    cpp_res = _run_script(_SCENARIO_SCRIPT, tmp_path, _env("1"), timeout=300)
    assert py_res["integrity"] == [["ok"]] and cpp_res["integrity"] == [["ok"]]
    assert py_res["fk"] == [] and cpp_res["fk"] == []

    # Compare log first for clearer failure localization.
    py_log, cpp_log = py_res["log"], cpp_res["log"]
    for key in py_log:
        assert py_log[key] == cpp_log.get(key), f"scenario mismatch at step {key}"
    assert py_res["db"] == cpp_res["db"]
    assert py_res["user_version"] == cpp_res["user_version"] == [[1]]
    # DDL SQL text matches (including indexes & FTS definitions).
    py_ddl = [tuple(r) for r in py_res["ddl"]]
    cpp_ddl = [tuple(r) for r in cpp_res["ddl"]]
    assert py_ddl == cpp_ddl


def _init_small_repo(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["git", "init", "-q", "-b", "main"],
        ["git", "config", "user.email", "a@b.c"],
        ["git", "config", "user.name", "T"],
        ["git", "config", "core.autocrlf", "false"],
    ):
        subprocess.run(cmd, cwd=p, check=True, capture_output=True)
    (p / "a.py").write_bytes(b"def one():\n    return 1\n\ndef two():\n    return 2\n")
    (p / "b.py").write_bytes("# 缓存模块\ndef cache_get():\n    return None\n".encode("utf-8"))
    subprocess.run(["git", "add", "."], cwd=p, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-qm", "c1"], cwd=p, check=True, capture_output=True)
    return p


def test_cross_engine_db_interoperability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KIMIX_NATIVE", "1")
    monkeypatch.setenv("KIMIX_NATIVE_MEMORY", "1")
    from kimix.memory import open_repomem

    # Direction 1: Python creates -> C++ opens/searches/mutates -> Python re-opens/verifies.
    r1 = _init_small_repo(tmp_path / "py_first")
    with open_repomem(r1, native=False, actor_role="human") as s:
        s.add(kind="lesson", id="p1", title="py first lesson", lifecycle="active",
              body={"when": "paging", "rule": "keep bounds"},
              anchors=[{"id": "a1", "path": "a.py", "start_line": 1, "end_line": 3, "rel": "applies_to"}])
    with open_repomem(r1, native=True, actor_role="human") as s:
        assert s.backend_name == "cpp"
        hits = s.search("paging", lifecycles=["active"])["cards"]
        assert [c["id"] for c in hits] == ["p1"]
        s.patch("p1", base_version=1, changes={"body": {"verify": "pytest"}})
        s.add(kind="pitfall", id="c1", title="cpp added", lifecycle="active",
              body={"when": "alloc", "rule": "check null"})
    with open_repomem(r1, native=False, actor_role="human") as s:
        assert s.backend_name == "python"
        m = s.get("p1")
        assert m["version"] == 2 and m["body"]["verify"] == "pytest"
        s.patch("c1", base_version=1, changes={"keywords": ["nullcheck"]})
        s.rebuild_fts()

    # Direction 2: C++ creates -> Python opens/mutates -> C++ re-opens/verifies.
    r2 = _init_small_repo(tmp_path / "cpp_first")
    with open_repomem(r2, native=True, actor_role="human") as s:
        s.add(kind="experience", id="e1", title="cpp first 缓存", lifecycle="active",
              body={"when": "重试", "rule": "退避"}, anchors=[{"path": "b.py", "start_line": 1, "end_line": 3}])
    with open_repomem(r2, native=False, actor_role="human") as s:
        hits = s.search("缓存", lifecycles=["active"])["cards"]
        assert [c["id"] for c in hits] == ["e1"]
        s.archive("e1")
        s.restore("e1")
    with open_repomem(r2, native=True, actor_role="human") as s:
        assert s.get("e1")["lifecycle"] == "active"
        assert len(s.reverse_lookup("b.py", 2, 3)["direct"]) >= 1
        s.delete(["e1"], s.delete_preview(ids=["e1"])["confirmation_token"], actor_role="human")
    with open_repomem(r2, native=False, actor_role="human") as s:
        from kimix.memory.errors import NotFoundError
        with pytest.raises(NotFoundError):
            s.get("e1")

    for r in (r1, r2):
        con = apsw.Connection(str(r / ".git" / "repomem" / "memory.db"))
        assert con.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert con.execute("PRAGMA foreign_key_check").fetchall() == []
        con.close()


def _db_snapshot(repo: Path) -> dict[str, object]:
    import re
    ts_re = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)")
    wt_re = re.compile(r"wt_[0-9a-f]{32}")

    def clean(v: object) -> object:
        if isinstance(v, str):
            return wt_re.sub("<WT>", ts_re.sub("<TS>", v))
        if isinstance(v, float):
            return round(v, 9)
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v

    con = apsw.Connection(str(repo / ".git" / "repomem" / "memory.db"))
    tables = [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        if not r[0].endswith(("_data", "_idx", "_content", "_docsize", "_config"))]
    out: dict[str, object] = {}
    for t in tables:
        q = f"SELECT * FROM {t}" + (" ORDER BY seq" if t == "memory_events" else "")
        rows = [clean(list(r)) for r in con.execute(q).fetchall()]
        if t != "memory_events":
            rows.sort(key=repr)
        out[t] = rows
    out["__integrity__"] = con.execute("PRAGMA integrity_check").fetchall()
    con.close()
    return out


def test_seeded_fuzz_240_ops_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import random

    from kimix.memory import open_repomem

    monkeypatch.setenv("KIMIX_NATIVE", "1")
    monkeypatch.setenv("KIMIX_NATIVE_MEMORY", "1")
    # Repo IDs and verified revisions include the initial commit hash. The two
    # fixtures can be created on opposite sides of a wall-clock second.
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2024-03-04T05:06:07Z")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2024-03-04T05:06:07Z")

    words = ["cursor", "paging", "缓存", "重试", "token", "alpha", "超时", "边界"]
    kinds = ["lesson", "experience", "pitfall", "decision", "fact"]
    rels = ["related", "supports", "contradicts", "derived_from"]

    def run_side(repo: Path, native: bool, seed: int) -> tuple[list[object], dict[str, object]]:
        rng = random.Random(seed)
        trace: list[object] = []
        created: list[str] = []

        def inv(fn: object) -> object:
            try:
                trace.append(["ok", None])
                return fn()  # type: ignore[operator]
            except Exception as e:
                trace.append(["err", getattr(e, "code", type(e).__name__)])
                return None

        with open_repomem(repo, native=native, actor_role="human", allow_agent_hard_delete=True) as svc:
            for step in range(240):
                ch = rng.randrange(12)
                mid = f"m_{rng.randrange(0, 36)}"
                if ch < 3:
                    kind = rng.choice(kinds)
                    life = rng.choice(["active", "draft", "archived"])
                    if life == "active" and kind in ("lesson", "experience", "pitfall"):
                        life = "draft"
                    body = {"when": rng.choice(words), "rule": rng.choice(words), "statement": rng.choice(words)}
                    anc = [{"id": f"a_{step}", "path": "a.py", "start_line": rng.randint(1, 3),
                            "end_line": rng.randint(4, 5), "rel": "applies_to"}]
                    r = inv(lambda: svc.add(kind=kind, id=mid, title=f"t{step} {rng.choice(words)}",
                                            body=body, lifecycle=life, anchors=anc, dedupe="off"))
                    if isinstance(r, dict) and r.get("created"):
                        created.append(mid)
                elif ch == 4 and created:
                    tgt = rng.choice(created)
                    patch = rng.choice([{"body": {"dont": rng.choice(words)}}, {"importance": round(rng.random(), 2)},
                                        {"title": "pt " + rng.choice(words)}, {"locked_by_human": rng.choice([True, False])}])
                    inv(lambda: svc.patch(tgt, base_version=None, changes=patch))
                elif ch == 5 and len(created) >= 2:
                    s1, d1 = rng.choice(created), rng.choice(created)
                    inv(lambda: svc.link(s1, dst_id=d1, rel=rng.choice(rels)))
                elif ch == 6 and created:
                    inv(lambda: svc.archive(rng.choice(created)))
                elif ch == 7 and created:
                    inv(lambda: svc.restore(rng.choice(created)))
                elif ch == 8 and created:
                    inv(lambda: svc.keep(rng.choice(created)))
                elif ch == 9:
                    inv(lambda: svc.search(rng.choice(words), top_k=6, lifecycles=["active", "draft", "archived"]))
                elif ch == 10 and created:
                    inv(lambda: svc.feedback(rng.choice(created), rng.choice(["helpful", "misleading"])))
                else:
                    inv(lambda: svc.reverse_lookup("a.py", 1, 3, context_lines=2))
            final_search = inv(lambda: svc.search("缓存", top_k=10, lifecycles=["active", "draft", "archived"]))
            batch = inv(lambda: svc.batch_get([f"m_{i}" for i in range(36)]))

        def clean_json(x: object) -> object:
            import re
            if isinstance(x, str):
                return re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|\+00:00)", "<TS>", x)
            if isinstance(x, float):
                return round(x, 9)
            if isinstance(x, dict):
                return {k: clean_json(v) for k, v in x.items() if k not in ("worktree_id", "root", "db_path", "git_common_dir")}
            if isinstance(x, list):
                return [clean_json(v) for v in x]
            return x

        return [clean_json(trace), clean_json(final_search), clean_json(batch)], _db_snapshot(repo)

    for seed in (7, 2026):
        r1 = _init_small_repo(tmp_path / f"fpy_{seed}")
        r2 = _init_small_repo(tmp_path / f"fcpp_{seed}")
        assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=r1) == subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=r2
        )
        py_out, py_db = run_side(r1, False, seed)
        cpp_out, cpp_db = run_side(r2, True, seed)
        assert py_out[0] == cpp_out[0], f"trace error-code sequence diverged for seed {seed}"
        assert py_out[1] == cpp_out[1]
        assert py_out[2] == cpp_out[2]
        assert py_db == cpp_db

