"""Benchmark RepoMem Python fallback (KIMIX_NATIVE_MEMORY=0) vs C++ (=1).

Measures bulk ingest throughput (single-row add and anchored import_jsonl), hybrid
search p50/p95/p99 (ASCII, CJK 2-char, identifier), reverse_lookup p50/p95/p99 on
clean and dirty worktrees, evaluate_code_change latency on a multi-file diff, pure
hash/norm/diff kernel throughput, peak RSS and tracemalloc peak.

Usage:
    uv run python tools/bench_memory_parity.py [--sizes 1000,10000,50000] [--out path.json]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_BIN = _REPO / "bin"
_NATIVE_FILE = "runtime_py.pyd" if sys.platform == "win32" else "runtime_py.so"


def _worker_env(mem_mode: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("KIMIX_NATIVE")}
    env["PYTHONPATH"] = os.pathsep.join([str(_REPO / "src"), str(_BIN), str(_REPO / "kimi-cli" / "src")])
    env["KIMIX_NATIVE"] = "1"
    env["KIMIX_NATIVE_MEMORY"] = mem_mode
    env["KIMIX_NATIVE_PATH"] = str(_BIN)
    env["PYTHONIOENCODING"] = "utf-8"
    env["GIT_AUTHOR_DATE"] = "2024-05-06T07:08:09Z"
    env["GIT_COMMITTER_DATE"] = "2024-05-06T07:08:09Z"
    return env


_WORKER_CODE = r"""
import json, os, sys, subprocess, tempfile, time, tracemalloc
from pathlib import Path
import orjson
from kimix.memory import open_repomem
from kimix.memory import native_bridge

N = int(os.environ["BENCH_N"])
shim = native_bridge.memory_shim()
native_used = shim.native_active()

def peak_rss_mb():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        m = PMC(); m.cb = ctypes.sizeof(PMC)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(m), m.cb)
        return round(m.PeakWorkingSetSize / (1024 * 1024), 2)
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0

def pct(xs, p):
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(len(xs) * p))], 3)

base = Path(tempfile.mkdtemp(prefix="repomem_bench_"))
repo = base / "repo"
repo.mkdir(parents=True)
for c in (["git", "init", "-q", "-b", "main"], ["git", "config", "user.email", "b@b.c"],
          ["git", "config", "user.name", "B"], ["git", "config", "core.autocrlf", "false"]):
    subprocess.run(c, cwd=repo, check=True, capture_output=True)
(repo / "mod.py").write_bytes(b"def alpha():\n    x = 1\n    return x\n\ndef beta():\n    y = 2\n    return y\n")
NF = 200
for k in range(NF):
    (repo / f"src_f{k}.py").write_bytes(("def func_%d():\n" % k + "\n".join(f"    v{j} = {j}" for j in range(20)) + "\n").encode())
subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
subprocess.run(["git", "commit", "-qm", "c1"], cwd=repo, check=True, capture_output=True)

res = {"N": N, "native_memory_active": native_used, "backend": None}

with open_repomem(repo, native=None, actor_role="human") as svc:
    res["backend"] = svc.backend_name

    t0 = time.perf_counter()
    for i in range(N):
        svc.add(kind="lesson", id=f"u{i}", title=f"cache paging token lesson {i % 97} cursor",
                lifecycle="active", body={"when": "缓存 refresh cursor", "rule": f"bound rule {i % 19}"},
                dedupe="off", importance=((i % 10) / 10.0))
    dt = time.perf_counter() - t0
    res["ingest_unanchored_sec"] = round(dt, 4)
    res["ingest_unanchored_ops_per_sec"] = round(N / dt, 1)

    svc.add(kind="lesson", id="seed", title="seed cursor cache lesson", lifecycle="active",
            body={"when": "缓存 refresh", "rule": "bound"}, anchors=[{"id": "sa", "path": "mod.py", "start_line": 1, "end_line": 3}])
    template = orjson.loads(svc.export_jsonl(ids=["seed"]).strip())
    t0 = time.perf_counter()
    cnt_import = 0
    for start_i in range(0, N, 2000):
        batch = []
        for i in range(start_i, min(N, start_i + 2000)):
            rec = orjson.loads(orjson.dumps(template))
            rec["memory"]["id"] = f"a{i}"
            rec["memory"]["title"] = f"anchored lesson {i % 83} 缓存 cursor alpha"
            fp = f"src_f{i % NF}.py"
            rec["anchors"][0]["anchor"]["id"] = f"aa{i}"
            rec["anchors"][0]["anchor"]["path"] = fp
            batch.append(orjson.dumps(rec).decode())
        svc.import_jsonl("\n".join(batch) + "\n", allow_update=False)
        cnt_import += len(batch)
    dt = time.perf_counter() - t0
    res["ingest_anchored_import_sec"] = round(dt, 4)
    res["ingest_anchored_import_ops_per_sec"] = round(cnt_import / dt, 1)

    rss_before = peak_rss_mb()
    tracemalloc.start()

    queries = ["缓存", "cursor paging", "alpha", "token bound", "refresh", "func_1"] * 4
    for q in queries[:6]:
        svc.search(q, top_k=10)
    st = []
    for q in queries:
        a = time.perf_counter()
        svc.search(q, top_k=10)
        st.append((time.perf_counter() - a) * 1000.0)
    res["search_p50_ms"], res["search_p95_ms"], res["search_p99_ms"] = pct(st, 0.5), pct(st, 0.95), pct(st, 0.99)

    lt_clean = []
    for k in range(30):
        fp = f"src_f{k % 40}.py"
        a = time.perf_counter()
        svc.reverse_lookup(fp, 2 + (k % 3), 4 + (k % 3))
        lt_clean.append((time.perf_counter() - a) * 1000.0)
    res["revlookup_clean_p50_ms"], res["revlookup_clean_p95_ms"] = pct(lt_clean, 0.5), pct(lt_clean, 0.95)

    tm_peak_bytes = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    res["tracemalloc_search_lookup_peak_mb"] = round(tm_peak_bytes / (1024 * 1024), 3)

    (repo / "mod.py").write_bytes(b"# inserted line 1\n# inserted line 2\n" + (repo / "mod.py").read_bytes())
    for k in range(0, NF, 10):
        fp = repo / f"src_f{k}.py"
        fp.write_bytes(b"# top comment\n" + fp.read_bytes())

    lt_dirty = []
    for k in range(20):
        fp = f"src_f{(k * 10) % NF}.py"
        a = time.perf_counter()
        svc.reverse_lookup(fp, 4 + (k % 3), 6 + (k % 3))
        lt_dirty.append((time.perf_counter() - a) * 1000.0)
    res["revlookup_dirty_p50_ms"], res["revlookup_dirty_p95_ms"] = pct(lt_dirty, 0.5), pct(lt_dirty, 0.95)

    txt = ("def foo_barBaz():\n    x = compute(1, 2)\n    return x  # comment\n\n" * 40)
    a = time.perf_counter()
    for _ in range(200):
        shim.norm_hash(txt, 5, 25)
    dt = time.perf_counter() - a
    res["norm_hash_k_per_sec"] = round(200 / dt / 1000.0, 2)
    res["tracemalloc_peak_mb"] = res["tracemalloc_search_lookup_peak_mb"]
    res["peak_rss_mb_before_load"] = rss_before
    res["peak_rss_mb_end"] = peak_rss_mb()

# 5. evaluate_code_change on a bounded 200-anchor corpus with a 50-file diff.
repo_ev = base / "repo_ev"
repo_ev.mkdir()
for c in (["git", "init", "-q", "-b", "main"], ["git", "config", "user.email", "b@b.c"],
          ["git", "config", "user.name", "B"], ["git", "config", "core.autocrlf", "false"]):
    subprocess.run(c, cwd=repo_ev, check=True, capture_output=True)
for k in range(50):
    (repo_ev / f"mod{k}.py").write_bytes((f"def f_{k}():\n    return {k}\n" * 10).encode())
subprocess.run(["git", "add", "."], cwd=repo_ev, check=True, capture_output=True)
subprocess.run(["git", "commit", "-qm", "c1"], cwd=repo_ev, check=True, capture_output=True)
with open_repomem(repo_ev, native=None, actor_role="human") as esvc:
    for i in range(200):
        esvc.add(kind="lesson", id=f"em{i}", title=f"impact lesson {i}", lifecycle="active",
                 body={"when": "w", "rule": "r"}, dedupe="off",
                 anchors=[{"path": f"mod{i % 50}.py", "start_line": 1, "end_line": 3}])
    for k in range(50):
        (repo_ev / f"mod{k}.py").write_bytes((f"def f_{k}():\n    value = {k} + 1\n" * 10).encode())
    it_lat = []
    for _ in range(3):
        a = time.perf_counter()
        esvc.evaluate_change("HEAD", "worktree")
        it_lat.append((time.perf_counter() - a) * 1000.0)
res["evaluate_change_corpus_memories"] = 200
res["evaluate_change_mean_ms"] = round(sum(it_lat) / len(it_lat), 3)
res["evaluate_change_min_ms"] = round(min(it_lat), 3)
print(json.dumps(res))
"""

def run_one(size: int, mem_mode: str) -> dict:
    env = _worker_env(mem_mode)
    env["BENCH_N"] = str(size)
    p = subprocess.run(
        [sys.executable, "-c", _WORKER_CODE],
        env=env,
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=1800,
    )
    if p.returncode != 0:
        raise RuntimeError(f"benchmark worker N={size} mode={mem_mode} failed:\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def _ratio(a: float, b: float) -> float:
    return round(a / b, 2) if b else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="1000,10000", help="Comma-separated N sizes (e.g. 1000,10000,50000)")
    ap.add_argument("--out", default="", help="Optional JSON output file path")
    args = ap.parse_args()

    native_file = _BIN / _NATIVE_FILE
    if not native_file.is_file():
        print(f"Native extension not staged at {native_file}; cannot compare C++ backend.", file=sys.stderr)
        return 2

    sizes = [int(s) for s in args.sizes.split(",") if s.strip()]
    report = {"sizes": {}, "binary_size_mb": round(native_file.stat().st_size / (1024 * 1024), 2)}
    for n in sizes:
        print(f"Running benchmark N={n} Python (KIMIX_NATIVE_MEMORY=0)...", flush=True)
        py = run_one(n, "0")
        print(f"Running benchmark N={n} C++ (KIMIX_NATIVE_MEMORY=1)...", flush=True)
        cpp = run_one(n, "1")
        summary = {
            "py": py,
            "cpp": cpp,
            "ratios_py_over_cpp": {
                "ingest_unanchored_throughput": _ratio(py["ingest_unanchored_ops_per_sec"], cpp["ingest_unanchored_ops_per_sec"]),
                "ingest_anchored_import_throughput": _ratio(py["ingest_anchored_import_ops_per_sec"], cpp["ingest_anchored_import_ops_per_sec"]),
                "search_p95_speedup": _ratio(py["search_p95_ms"], cpp["search_p95_ms"]),
                "revlookup_clean_p95_speedup": _ratio(py["revlookup_clean_p95_ms"], cpp["revlookup_clean_p95_ms"]),
                "revlookup_dirty_p95_speedup": _ratio(py["revlookup_dirty_p95_ms"], cpp["revlookup_dirty_p95_ms"]),
                "evaluate_change_mean_speedup": _ratio(py["evaluate_change_mean_ms"], cpp["evaluate_change_mean_ms"]),
                "norm_hash_throughput": _ratio(cpp["norm_hash_k_per_sec"], py["norm_hash_k_per_sec"]),
                "tracemalloc_peak_reduction_pct": round(100.0 * (1.0 - cpp["tracemalloc_peak_mb"] / max(py["tracemalloc_peak_mb"], 1e-6)), 1),
            },
        }
        report["sizes"][str(n)] = summary
        print(json.dumps(summary["ratios_py_over_cpp"], indent=2), flush=True)
        print(
            f"  search p95: py={py['search_p95_ms']}ms cpp={cpp['search_p95_ms']}ms | "
            f"revlookup clean p95: py={py['revlookup_clean_p95_ms']}ms cpp={cpp['revlookup_clean_p95_ms']}ms | "
            f"impact mean: py={py['evaluate_change_mean_ms']}ms cpp={cpp['evaluate_change_mean_ms']}ms | "
            f"tracemalloc MB: py={py['tracemalloc_peak_mb']} cpp={cpp['tracemalloc_peak_mb']}",
            flush=True,
        )

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote benchmark report to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
