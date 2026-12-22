"""Repository retrieval core (Phase 3).

Modules:
- :mod:`kimi_cli.repo.repo_map` — incremental semantic repository map
- :mod:`kimi_cli.repo.dep_graph` — dependency-closure expansion
- :mod:`kimi_cli.repo.hybrid_search` — RRF hybrid repository search
- :mod:`kimi_cli.repo.context_allocator` — value-per-token context allocation
- :mod:`kimi_cli.repo.metrics` — retrieval quality telemetry
"""

from __future__ import annotations

from typing import Any

from kimi_cli.repo.repo_map import (
    FileRecord,
    RepoMapStats,
    Symbol,
    abuild_repo_map,
    arefresh_repo_map_file,
    build_repo_map,
    ensure_repo_map,
    extract_file_record,
    load_repo_map_records,
    refresh_repo_map_file,
    render_repo_map,
    repo_map_query,
    repo_map_records,
)

__all__ = [
    "FileRecord",
    "RepoMapStats",
    "Symbol",
    "abuild_repo_map",
    "arefresh_repo_map_file",
    "build_repo_map",
    "ensure_repo_map",
    "extract_file_record",
    "load_repo_map_records",
    "refresh_repo_map_file",
    "render_repo_map",
    "repo_map_query",
    "repo_map_records",
    # Lazy re-exports (imported on first attribute access).
    "ClosureSpan",
    "Candidate",
    "AllocatedItem",
    "SearchResult",
    "HybridSearchIndex",
    "allocate_context",
    "expand_dependency_closure",
    "hybrid_search",
    "hybrid_search_sync",
    "warm_hybrid_search_import",
    "read_retrieval_metrics",
    "record_file_edit",
    "record_retrieval_result",
    "finalize_retrieval_turn",
    "summarize_retrieval_metrics",
    "consume_retrieval_metrics",
    # Phase 4 environment reconnaissance + impact-based test selection.
    "EnvRecon",
    "ImpactResult",
    "discover_env_recon",
    "get_env_recon",
    "load_env_recon",
    "record_baseline_status",
    "select_impacted_tests",
    "aselect_impacted_tests",
]

_LAZY: dict[str, tuple[str, str]] = {
    "ClosureSpan": ("kimi_cli.repo.dep_graph", "ClosureSpan"),
    "expand_dependency_closure": ("kimi_cli.repo.dep_graph", "expand_dependency_closure"),
    "Candidate": ("kimi_cli.repo.context_allocator", "Candidate"),
    "AllocatedItem": ("kimi_cli.repo.context_allocator", "AllocatedItem"),
    "allocate_context": ("kimi_cli.repo.context_allocator", "allocate_context"),
    "SearchResult": ("kimi_cli.repo.hybrid_search", "SearchResult"),
    "HybridSearchIndex": ("kimi_cli.repo.hybrid_search", "HybridSearchIndex"),
    "hybrid_search": ("kimi_cli.repo.hybrid_search", "hybrid_search"),
    "hybrid_search_sync": ("kimi_cli.repo.hybrid_search", "hybrid_search_sync"),
    "warm_hybrid_search_import": ("kimi_cli.repo.hybrid_search", "warm_hybrid_search_import"),
    "read_retrieval_metrics": ("kimi_cli.repo.metrics", "read_retrieval_metrics"),
    "record_file_edit": ("kimi_cli.repo.metrics", "record_file_edit"),
    "record_retrieval_result": ("kimi_cli.repo.metrics", "record_retrieval_result"),
    "finalize_retrieval_turn": ("kimi_cli.repo.metrics", "finalize_retrieval_turn"),
    "summarize_retrieval_metrics": ("kimi_cli.repo.metrics", "summarize_retrieval_metrics"),
    "consume_retrieval_metrics": ("kimi_cli.repo.metrics", "consume_retrieval_metrics"),
    "EnvRecon": ("kimi_cli.repo.env_recon", "EnvRecon"),
    "discover_env_recon": ("kimi_cli.repo.env_recon", "discover_env_recon"),
    "get_env_recon": ("kimi_cli.repo.env_recon", "get_env_recon"),
    "load_env_recon": ("kimi_cli.repo.env_recon", "load_env_recon"),
    "record_baseline_status": ("kimi_cli.repo.env_recon", "record_baseline_status"),
    "ImpactResult": ("kimi_cli.repo.test_impact", "ImpactResult"),
    "select_impacted_tests": ("kimi_cli.repo.test_impact", "select_impacted_tests"),
    "aselect_impacted_tests": ("kimi_cli.repo.test_impact", "aselect_impacted_tests"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(target[0])
    value = getattr(module, target[1])
    globals()[name] = value
    return value
