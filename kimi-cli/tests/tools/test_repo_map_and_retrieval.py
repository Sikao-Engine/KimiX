"""Phase 3 Part A retrieval core tests.

Covers: unified generated-code / scope exclusion policy, semantic repo map +
incremental refresh, dependency closure, hybrid RRF search (lexical + symbol +
git boost + warm-import discipline), value-per-token context allocation,
retrieval telemetry JSONL, and bounded git context.
"""

from __future__ import annotations

import asyncio
import builtins
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from kaos.path import KaosPath

from kimi_cli.repo.context_allocator import Candidate, allocate_context
from kimi_cli.repo.dep_graph import expand_dependency_closure
from kimi_cli.repo.hybrid_search import (
    HybridSearchIndex,
    _select_backend,
    hybrid_search,
    hybrid_search_sync,
    warm_hybrid_search_import,
)
from kimi_cli.repo.metrics import (
    consume_retrieval_metrics,
    finalize_retrieval_turn,
    get_retrieval_metrics,
    read_retrieval_metrics,
    record_file_edit,
    record_retrieval_result,
    summarize_retrieval_metrics,
)
from kimi_cli.repo.repo_map import (
    build_repo_map,
    load_repo_map_records,
    refresh_repo_map_file,
    render_repo_map,
    repo_map_query,
)
from kimi_cli.utils.retrieval_ignore import (
    glob_exclude_patterns,
    ignore_reason,
    is_ignored_path,
)
from kimi_cli.utils.tokens import count_tokens


def _make_multi_language_repo(root: Path) -> None:
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "node_modules" / "pkg").mkdir(parents=True)
    (root / ".venv" / "lib").mkdir(parents=True)
    (root / "src" / "pkg" / "__init__.py").write_text(
        "from .core import greet\n__all__ = ['greet']\n", encoding="utf-8"
    )
    (root / "src" / "pkg" / "core.py").write_text(
        '''"""Core module."""\nfrom .helpers import helper_fn\n\n\ndef greet(name: str) -> str:\n    """Greet someone."""\n    return helper_fn(name)\n\n\nclass Greeter:\n    """A greeter."""\n\n    def say(self, text: str) -> str:\n        return greet(text)\n''',
        encoding="utf-8",
    )
    (root / "src" / "pkg" / "helpers.py").write_text(
        '''"""Helpers."""\n\n\ndef helper_fn(x: str) -> str:\n    return f"hi {x}"\n''',
        encoding="utf-8",
    )
    (root / "tests" / "test_core.py").write_text(
        "from pkg.core import greet\n\n\ndef test_greet():\n    assert greet('a')\n",
        encoding="utf-8",
    )
    (root / "web").mkdir()
    (root / "web" / "app.ts").write_text(
        '''import { helper } from "./helper";\n\nexport class App {\n  run(x: string): string {\n    return helper(x);\n  }\n}\n\nexport function helper(x: string): string {\n  return x;\n}\n''',
        encoding="utf-8",
    )
    (root / "web" / "helper.ts").write_text(
        "export function helperFromSource(x: string) { return x; }\n", encoding="utf-8"
    )
    (root / "main.go").write_text(
        'package main\nimport "fmt"\n\ntype Server struct {}\n\nfunc main() { fmt.Println("hi") }\n',
        encoding="utf-8",
    )
    (root / "lib.rs").write_text(
        "use crate::foo;\n\npub struct Engine {}\n\npub fn run() {}\n", encoding="utf-8"
    )
    (root / "native" / "main.cpp").parent.mkdir(parents=True)
    (root / "native" / "main.cpp").write_text(
        '#include <vector>\nclass Widget {\npublic:\n  void draw() {}\n};\nint main() { return 0; }\n',
        encoding="utf-8",
    )
    # Ignored / generated noise that must never enter the map.
    (root / "node_modules" / "pkg" / "index.js").write_text(
        "export function noisyNodeModule() {}\n", encoding="utf-8"
    )
    (root / ".venv" / "lib" / "site.py").write_text("def venv_noise(): pass\n", encoding="utf-8")
    (root / "proto_pb2.py").write_text("# generated proto\ndef proto_fn(): pass\n", encoding="utf-8")
    (root / "bundle.min.js").write_text("function minifiedNoise(){}\n", encoding="utf-8")
    (root / "uv.lock").write_text("lockfile noise\n", encoding="utf-8")
    (root / "auto_generated.py").write_text(
        "# @generated\ndef generated_fn():\n    pass\n", encoding="utf-8"
    )


# ═══════════════════════════════════════════════════════════════════════════
# A1 — unified generated-code & scope exclusion policy
# ═══════════════════════════════════════════════════════════════════════════


def test_unified_ignore_policy_combines_all_sources(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".gitignore").write_text("ignored_by_git.log\n!keep_me.log\n", encoding="utf-8")
    (root / ".kimix").mkdir()
    (root / ".kimix" / "config.json").write_text(
        '{"retrieval": {"exclude_globs": ["*.snap", "vendor/**"]}, '
        '"protected_read_paths": ["secrets"]}',
        encoding="utf-8",
    )
    (root / "src").mkdir()
    (root / "src" / "keep.py").write_text("def keep(): pass\n", encoding="utf-8")
    (root / "ignored_by_git.log").write_text("x\n", encoding="utf-8")
    (root / "keep_me.log").write_text("x\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "x.js").write_text("x\n", encoding="utf-8")
    (root / "proto_pb2.py").write_text("x\n", encoding="utf-8")
    (root / "uv.lock").write_text("x\n", encoding="utf-8")
    (root / "app.min.js").write_text("x\n", encoding="utf-8")
    (root / "foo.snap").write_text("x\n", encoding="utf-8")
    (root / "vendor").mkdir()
    (root / "vendor" / "v.py").write_text("x\n", encoding="utf-8")
    (root / "secrets").mkdir()
    (root / "secrets" / "key.txt").write_text("x\n", encoding="utf-8")
    (root / "header_gen.py").write_text(
        "# @generated\n# do not edit\nprint('x')\n", encoding="utf-8"
    )

    assert ignore_reason(root / "src" / "keep.py", root=root) is None
    assert ignore_reason(root / "ignored_by_git.log", root=root) == "gitignore"
    # Explicit gitignore negation wins over the native/ignored default checks.
    assert ignore_reason(root / "keep_me.log", root=root) is None
    assert ignore_reason(root / "node_modules" / "x.js", root=root) == "ignored_name"
    assert ignore_reason(root / "proto_pb2.py", root=root) == "generated_name"
    assert ignore_reason(root / "uv.lock", root=root) == "lockfile"
    assert ignore_reason(root / "app.min.js", root=root) == "minified"
    assert ignore_reason(root / "foo.snap", root=root) == "config_exclude"
    assert ignore_reason(root / "vendor" / "v.py", root=root) == "config_exclude"
    assert ignore_reason(root / "secrets" / "key.txt", root=root) == "protected_path"
    assert (
        ignore_reason(
            root / "header_gen.py",
            root=root,
            check_header=True,
            content=(root / "header_gen.py").read_text(encoding="utf-8"),
        )
        == "generated_header"
    )
    # include_ignored bypasses everything.
    assert not is_ignored_path(root / "proto_pb2.py", root=root, include_ignored=True)

    patterns = glob_exclude_patterns(root)
    assert "uv.lock" in patterns
    assert "*.min.js" in patterns
    assert "*_pb2.py" in patterns
    assert "*.snap" in patterns
    assert "node_modules" in patterns


async def test_grep_and_glob_apply_unified_ignore_policy(
    grep_tool, glob_tool, session, temp_work_dir: KaosPath
) -> None:
    await (temp_work_dir / "keep.py").write_text("NEEDLE_TOKEN\n", encoding="utf-8")
    # ripgrep only honors .gitignore inside a git repository.
    (Path(str(temp_work_dir)) / ".git").mkdir(exist_ok=True)
    await (temp_work_dir / ".gitignore").write_text("ignored.log\n", encoding="utf-8")
    await (temp_work_dir / "proto_pb2.py").write_text("NEEDLE_TOKEN\n", encoding="utf-8")
    await (temp_work_dir / "bundle.min.js").write_text("NEEDLE_TOKEN\n", encoding="utf-8")
    await (temp_work_dir / "uv.lock").write_text("NEEDLE_TOKEN\n", encoding="utf-8")
    await (temp_work_dir / "ignored.log").write_text("NEEDLE_TOKEN\n", encoding="utf-8")

    from kimi_cli.tools.file.grep_local import Params as GrepParams

    result = await grep_tool(
        GrepParams(
            pattern="NEEDLE_TOKEN",
            path=str(temp_work_dir),
            output_mode="files_with_matches",
        )
    )
    # fall back to backup engine assertion style too (rg pipeline may be async);
    assert not result.is_error
    assert "keep.py" in result.output
    assert "proto_pb2.py" not in result.output
    assert "bundle.min.js" not in result.output
    assert "uv.lock" not in result.output
    assert "ignored.log" not in result.output

    result_all = await grep_tool(
        GrepParams(
            pattern="NEEDLE_TOKEN",
            path=str(temp_work_dir),
            output_mode="files_with_matches",
            include_ignored=True,
        )
    )
    assert not result_all.is_error
    assert "proto_pb2.py" in result_all.output

    from kimi_cli.tools.file.glob import Params as GlobParams

    glob_result = await glob_tool(GlobParams(pattern="*.py", directory=str(temp_work_dir)))
    assert not glob_result.is_error
    assert "keep.py" in glob_result.output
    assert "proto_pb2.py" not in glob_result.output
    glob_js = await glob_tool(GlobParams(pattern="*.js", directory=str(temp_work_dir)))
    assert not glob_js.is_error
    assert "bundle.min.js" not in glob_js.output
    glob_lock = await glob_tool(GlobParams(pattern="*.lock", directory=str(temp_work_dir)))
    assert "uv.lock" not in glob_lock.output

    glob_all = await glob_tool(
        GlobParams(
            pattern="*.py",
            directory=str(temp_work_dir),
            respect_gitignore=False,
        )
    )
    assert "proto_pb2.py" in glob_all.output

    # Unified policy calls still flow into retrieval telemetry.
    tools_seen = {
        r.get("tool")
        for r in read_retrieval_metrics(session)
        if r.get("type") == "retrieval_call"
    }
    assert "grep" in tools_seen
    assert "glob" in tools_seen


# ═══════════════════════════════════════════════════════════════════════════
# A2 — semantic repository map
# ═══════════════════════════════════════════════════════════════════════════


def test_repo_map_builds_multilanguage_and_excludes_noise(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _make_multi_language_repo(root)
    stats = build_repo_map(root)
    records = load_repo_map_records(root)
    paths = set(records)

    # Multi-language extraction.
    assert "src/pkg/core.py" in paths
    core = records["src/pkg/core.py"]
    assert core.language == "python"
    assert core.doc == "Core module."
    assert any(s.full_name == "greet" and s.signature.startswith("def greet") for s in core.symbols)
    assert any(s.full_name == "Greeter.say" for s in core.symbols)
    assert "web/app.ts" in paths
    app = records["web/app.ts"]
    assert app.language == "typescript"
    assert any(s.name == "App" for s in app.symbols)
    assert "./helper" in app.imports
    assert "main.go" in paths and any(s.name == "Server" for s in records["main.go"].symbols)
    assert "lib.rs" in paths and any(s.name == "Engine" for s in records["lib.rs"].symbols)
    assert "native/main.cpp" in paths
    assert any(s.name == "Widget" for s in records["native/main.cpp"].symbols)

    # Noise exclusion: node_modules / .venv / *_pb2.py / @generated / lock / min.
    assert not any("node_modules" in p for p in paths)
    assert not any(".venv" in p for p in paths)
    assert "proto_pb2.py" not in paths
    assert "bundle.min.js" not in paths
    assert "uv.lock" not in paths
    assert "auto_generated.py" not in paths

    # Entry points + test mapping + PageRank.
    entries = repo_map_query(root)
    assert entries
    top_entry_points = entries[0].get("entry_points") or []
    assert any(
        p in ("main.go", "native/main.cpp") for p in top_entry_points
    ), f"expected main.go/main.cpp entry points, got {top_entry_points}"
    core_query = repo_map_query(root, "Greeter")
    assert core_query
    assert core_query[0]["rel_path"] == "src/pkg/core.py"
    assert core_query[0]["tests"] == ["tests/test_core.py"]
    assert records["src/pkg/core.py"].pagerank > 0.0

    # Compact summary <= 400 tokens.
    rendered = render_repo_map(root, max_tokens=400)
    assert count_tokens(rendered) <= 400
    assert "src/pkg/core.py" in rendered
    assert "Tests:" in rendered or "test_core.py" in rendered

    # Second incremental build reuses unchanged records.
    stats2 = build_repo_map(root)
    assert stats2.files_parsed == 0
    assert stats2.files_unchanged >= stats.files_indexed


def test_repo_map_incremental_single_file_refresh_under_50ms(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _make_multi_language_repo(root)
    build_repo_map(root)
    core_path = root / "src" / "pkg" / "core.py"
    core_path.write_text(
        core_path.read_text(encoding="utf-8")
        + "\n\ndef newly_added(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    started = time.perf_counter()
    updated = refresh_repo_map_file(root, core_path)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert updated is True
    assert elapsed_ms < 50.0, f"single-file refresh took {elapsed_ms:.1f} ms"
    records = load_repo_map_records(root)
    assert any(s.name == "newly_added" for s in records["src/pkg/core.py"].symbols)
    # Other records untouched (no full re-parse side effects).
    assert "web/app.ts" in records

    # A no-op refresh (unchanged file) reports False.
    assert refresh_repo_map_file(root, core_path) is False


async def test_write_tool_hook_incrementally_refreshes_repo_map(
    write_file_tool, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    (root / "pkg").mkdir()
    f = root / "pkg" / "mod.py"
    f.write_text("def first() -> int:\n    return 1\n", encoding="utf-8")
    build_repo_map(root)
    assert any(s.name == "first" for s in load_repo_map_records(root)["pkg/mod.py"].symbols)
    from kimi_cli.tools.file.write import Params as WriteParams

    result = await write_file_tool(
        WriteParams(
            file_path=str(f),
            content="def first() -> int:\n    return 1\n\n\ndef second() -> int:\n    return 2\n",
        )
    )
    assert not result.is_error, result.message
    records = load_repo_map_records(root)
    assert any(s.name == "second" for s in records["pkg/mod.py"].symbols)


# ═══════════════════════════════════════════════════════════════════════════
# A5 — dependency closure
# ═══════════════════════════════════════════════════════════════════════════


def test_dependency_closure_ranked_and_budgeted(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _make_multi_language_repo(root)
    build_repo_map(root)
    spans = expand_dependency_closure(
        root,
        ["src/pkg/core.py"],
        depth=2,
        token_budget=600,
        include_tests=True,
    )
    assert spans
    total = sum(s.token_cost for s in spans)
    assert total <= 600
    paths = [s.rel_path for s in spans]
    assert "src/pkg/core.py" in paths
    # Direct import (helpers) ranks above mapped tests and 2-hop dependents.
    helper_idx = next((i for i, s in enumerate(spans) if s.rel_path == "src/pkg/helpers.py"), None)
    test_idx = next((i for i, s in enumerate(spans) if s.rel_path == "tests/test_core.py"), None)
    assert helper_idx is not None
    if test_idx is not None:
        assert helper_idx < test_idx
    # include_tests=False drops test files.
    spans_no_tests = expand_dependency_closure(
        root, ["src/pkg/core.py"], depth=2, token_budget=600, include_tests=False
    )
    assert all("tests/" not in s.rel_path for s in spans_no_tests)

    # Symbol seed resolves to the exact symbol span.
    sym_spans = expand_dependency_closure(
        root, ["Greeter.say"], depth=1, token_budget=600, include_tests=False
    )
    assert sym_spans
    assert sym_spans[0].rel_path == "src/pkg/core.py"
    assert sym_spans[0].symbol == "Greeter.say"
    assert "def say" in sym_spans[0].text

    # Tight budget still trims spans.
    tight = expand_dependency_closure(
        root, ["src/pkg/core.py"], depth=2, token_budget=40, include_tests=True
    )
    assert sum(s.token_cost for s in tight) <= 40


# ═══════════════════════════════════════════════════════════════════════════
# A5 — hybrid RRF search
# ═══════════════════════════════════════════════════════════════════════════


def test_hybrid_rrf_search_lexical_symbol_and_git_boost(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _make_multi_language_repo(root)
    assert warm_hybrid_search_import() is True
    # Lexical query matches the helper file.
    hits = hybrid_search_sync(root, "helper_fn", limit=5)
    assert hits
    assert any(h.rel_path == "src/pkg/helpers.py" for h in hits)
    assert any("lexical" in h.signals for h in hits)
    # Symbol exact query favors the symbol chunk.
    hits_sym = hybrid_search_sync(root, "Greeter", limit=5)
    assert hits_sym
    assert hits_sym[0].rel_path == "src/pkg/core.py"
    assert any("symbol" in h.signals for h in hits_sym)

    # Git boost: same lexical match in two files, dirty file gets boosted.
    (root / "src" / "pkg" / "clean.py").write_text(
        "def shared_token(): return 'x'\n", encoding="utf-8"
    )
    (root / "src" / "pkg" / "dirty.py").write_text(
        "def shared_token(): return 'y'\n", encoding="utf-8"
    )
    build_repo_map(root)
    baseline = hybrid_search_sync(root, "shared_token", limit=5)
    assert baseline
    boosted = hybrid_search_sync(
        root, "shared_token", limit=5, git_boost={"src/pkg/dirty.py": 1.0}
    )
    assert boosted
    assert boosted[0].rel_path == "src/pkg/dirty.py"
    assert "git" in boosted[0].signals

    # Optional DenseEmbedder protocol is fused when supplied (off by default).
    class _FakeDense:
        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] if "lib.rs" in t or "run" in t else [0.0, 1.0] for t in texts]

    dense_hits = hybrid_search_sync(
        root, "zzz_no_lexical_match", limit=5, dense_embedder=_FakeDense()
    )
    assert dense_hits
    assert any("dense" in h.signals for h in dense_hits)

    # Token-budgeted results.
    trimmed = hybrid_search_sync(root, "helper_fn", limit=10, token_budget=50)
    assert sum(h.token_cost for h in trimmed) <= 50


async def test_hybrid_search_async_off_loop_and_no_lazy_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    _make_multi_language_repo(root)
    assert warm_hybrid_search_import() is True
    assert _select_backend(False, {"kimix.retrieval": object()}) is None
    results = await hybrid_search(root, "greet", limit=3)
    assert results
    assert results[0].rel_path == "src/pkg/core.py"

    # Worker-thread path must never trigger a lazy ``import kimix.retrieval``.
    import kimi_cli.repo.hybrid_search as hs

    hs._BACKEND_CLASSES = None
    hs._RETRIEVAL_MODULE = None
    hs._RETRIEVAL_WARMED = False
    imported: list[str] = []
    real_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name.startswith("kimix.retrieval"):
            imported.append(name)
            raise AssertionError("lazy kimix.retrieval import inside worker thread")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    holder: list[list] = []

    def worker() -> None:
        holder.append(hybrid_search_sync(root, "greet", limit=3))

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(15)
    assert not thread.is_alive()
    assert holder and holder[0]
    assert imported == []


# ═══════════════════════════════════════════════════════════════════════════
# A5 — context allocator
# ═══════════════════════════════════════════════════════════════════════════


def test_context_allocator_value_per_token_mmr_and_downgrade() -> None:
    candidates = [
        Candidate(id="low", relevance_score=0.2, token_cost=100, full_text="alpha beta"),
        Candidate(id="high", relevance_score=1.0, token_cost=50, full_text="gamma delta"),
        Candidate(id="mid", relevance_score=0.6, token_cost=50, full_text="epsilon zeta"),
        Candidate(
            id="dup",
            relevance_score=0.95,
            token_cost=50,
            full_text="gamma delta",
        ),
        Candidate(
            id="downgrade",
            relevance_score=0.9,
            token_cost=200,
            full_text="eta theta iota",
            outline_text="eta theta",
            outline_token_cost=20,
        ),
        Candidate(
            id="in_ctx",
            relevance_score=5.0,
            token_cost=10,
            already_in_context=True,
            full_text="already there",
        ),
    ]
    allocated = allocate_context(candidates, token_budget=100)
    ids = [item.id for item in allocated]
    assert "in_ctx" not in ids  # already in context costs no budget
    assert "high" in ids
    assert "dup" not in ids  # near-duplicate dropped by MMR dedup
    assert sum(item.token_cost for item in allocated) <= 100
    assert allocated[0].id == "high"  # best value-per-token (1.0/50)
    assert allocated[0].value_per_token == pytest.approx(1.0 / 50)

    # Tight budget triggers full-body -> outline downgrade.
    tight = allocate_context(
        [
            Candidate(
                id="body",
                relevance_score=1.0,
                token_cost=180,
                full_text="x " * 100,
                outline_text="outline-stub",
                outline_token_cost=12,
            )
        ],
        token_budget=20,
    )
    assert len(tight) == 1
    assert tight[0].downgraded is True
    assert tight[0].text == "outline-stub"
    assert tight[0].token_cost == 12

    # No downgrade available -> candidate skipped.
    none_fit = allocate_context(
        [Candidate(id="big", relevance_score=1.0, token_cost=180, full_text="y" * 100)],
        token_budget=20,
    )
    assert none_fit == []


# ═══════════════════════════════════════════════════════════════════════════
# A7 — retrieval quality telemetry
# ═══════════════════════════════════════════════════════════════════════════


def test_retrieval_metrics_jsonl_record_and_summary(session) -> None:
    tracker = get_retrieval_metrics(session)
    assert tracker is not None
    tracker.begin_turn("turn-1")
    record_retrieval_result(
        session,
        "read",
        output="hello world " * 20,
        files_retrieved=["a.py"],
        duplicate_read_saved_tokens=42,
    )
    record_retrieval_result(
        session, "grep", output="a.py:1:match", files_retrieved=["a.py", "b.py"]
    )
    record_file_edit(session, "a.py")
    finalize_retrieval_turn(session, "turn-1")

    path = Path(session.dir) / "retrieval_metrics.jsonl"
    assert path.is_file()
    records = consume_retrieval_metrics(session)
    assert records == read_retrieval_metrics(session)
    calls = [r for r in records if r.get("type") == "retrieval_call"]
    assert len(calls) == 2
    read_call = next(r for r in calls if r["tool"] == "read")
    assert read_call["bytes_returned"] > 0
    assert read_call["tokens_returned"] > 0
    assert read_call["duplicate_read_saved_tokens"] == 42
    assert read_call["files_retrieved"] == ["a.py"]
    assert "files_subsequently_edited" in read_call
    summaries = [r for r in records if r.get("type") == "turn_summary"]
    assert summaries
    assert summaries[-1]["files_retrieved"] == ["a.py", "b.py"]
    assert summaries[-1]["files_subsequently_edited"] == ["a.py"]

    summary = summarize_retrieval_metrics(records)
    assert summary["calls"] == {"read": 1, "grep": 1}
    assert summary["duplicate_read_saved_tokens"] == 42
    assert summary["files_subsequently_edited"] == ["a.py"]
    # Failure isolation: a broken session object never raises.
    assert get_retrieval_metrics(None) is None
    record_retrieval_result(None, "read", output="x")


# ═══════════════════════════════════════════════════════════════════════════
# A6 — bounded git context (main-agent orientation)
# ═══════════════════════════════════════════════════════════════════════════


async def test_git_context_bounded_and_helpers(temp_work_dir: KaosPath) -> None:
    root = Path(str(temp_work_dir))
    async def git(*args: str) -> None:
        proc = await asyncio.create_subprocess_exec(
            "git", *args, cwd=root,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        await proc.communicate()

    await git("init")
    await git("config", "user.email", "test@test.com")
    await git("config", "user.name", "Test")
    (root / "hello.py").write_text("def hello():\n    return 1\n", encoding="utf-8")
    await git("add", ".")
    await git("commit", "-m", "initial commit")
    (root / "hello.py").write_text("def hello():\n    return 2\n", encoding="utf-8")

    from kimi_cli.utils.git_context import (
        collect_git_context,
        git_blame_range,
        git_changed_files,
        git_file_history,
    )

    ctx = await collect_git_context(temp_work_dir)
    assert "<git-context>" in ctx and "</git-context>" in ctx
    assert "Working directory:" in ctx
    assert "Branch:" in ctx
    assert "Dirty files" in ctx
    assert "hello.py" in ctx
    assert count_tokens(ctx) <= 250

    changed = await git_changed_files(temp_work_dir)
    assert "hello.py" in changed
    history = await git_file_history(temp_work_dir, "hello.py", max_commits=5)
    assert history and "initial commit" in history
    blame = await git_blame_range(temp_work_dir, "hello.py", 1, 1)
    assert blame and "hello" in blame
