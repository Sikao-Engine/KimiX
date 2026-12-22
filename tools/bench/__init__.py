"""Benchmark / evaluation harness for Kimi Agent (Phase 6, D6, missing_features §2.9).

The package is intentionally importable as a standalone tools package
(``tools`` is a PEP 420 namespace package rooted at the repository).  Modules:

* :mod:`tools.bench.run_bench` — isolated per-(task, run) benchmark runner.
* :mod:`tools.bench.report` — aggregation, stratified bootstrap CI, feature
  trigger counts, group comparison, config-matrix ablations, budget curves and
  stratification analytics.
* :mod:`tools.bench.attribute_failures` — heuristic failure attribution.
* :mod:`tools.bench.profile` — YAML/JSON benchmark profile loading and
  config-override application.
* :mod:`tools.bench.waste_and_retrieval` — retrieval quality metrics and waste
  detectors over ``wire.jsonl`` / ``token_ledger.jsonl`` /
  ``retrieval_metrics.jsonl``.
* :mod:`tools.bench.regression` — baseline regression CI gate (Markdown + JSON,
  non-zero exit on regression).
"""

from __future__ import annotations

__all__ = [
    "attribute_failures",
    "profile",
    "regression",
    "report",
    "run_bench",
    "waste_and_retrieval",
]

BENCH_VERSION = "1.0"
