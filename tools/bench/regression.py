"""Benchmark regression monitoring / CI gate (Phase 6 §2.9).

Compares a candidate benchmark summary against a baseline JSON snapshot
(``tools/bench/baseline.json`` or ``--baseline``) and checks:

* ``solve_rate`` delta within tolerance of the baseline;
* ``verified_success_per_mtok`` above the configured floor / relative tolerance;
* ``waste_rate`` below the configured ceiling.

Emits a Markdown + JSON gate report and exits non-zero (1) on regression.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import orjson
import pendulum

if __package__ in (None, ""):  # pragma: no cover - support direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

__all__ = [
    "DEFAULT_BASELINE_PATH",
    "DEFAULT_TOLERANCES",
    "build_summary",
    "evaluate_gate",
    "load_gate_input",
    "main",
    "render_markdown",
]

DEFAULT_BASELINE_PATH = Path(__file__).resolve().with_name("baseline.json")

DEFAULT_TOLERANCES: dict[str, Any] = {
    "solve_rate_tolerance": 0.02,
    "verified_success_relative_tolerance": 0.05,
    "min_verified_success_per_mtok": None,
    "max_waste_rate": 0.25,
    "min_solve_rate": None,
    "require_verified_improvement": False,
}

_SUMMARY_KEYS = (
    "n_runs",
    "n_tasks",
    "solve_rate",
    "ci_low",
    "ci_high",
    "avg_total_tokens",
    "total_cost_usd",
    "verified_success_per_mtok",
    "cost_adjusted_solve_rate",
    "waste_rate",
)

_THRESHOLD_KEYS = tuple(DEFAULT_TOLERANCES)


def _float_or(raw: Any, default: float = 0.0) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    return float(raw)


def _subset(data: Mapping[str, Any]) -> dict[str, Any]:
    return {key: data.get(key) for key in _SUMMARY_KEYS if key in data}


def build_summary(runs_dir: Path | str) -> dict[str, Any]:
    """Build a regression-gate summary dict from a benchmark runs directory."""
    from tools.bench.report import aggregate, load_run_records
    from tools.bench.waste_and_retrieval import analyze_runs

    root = Path(runs_dir)
    records = load_run_records(root)
    report = aggregate(records, runs_dir=root).to_dict()
    analysis = analyze_runs(root)
    summary = dict(report)
    summary["waste_rate"] = float(analysis["waste"]["waste_rate"])
    summary["waste"] = analysis["waste"]
    summary["retrieval"] = analysis["retrieval"]
    return summary


def _resolve_thresholds(
    baseline: Mapping[str, Any], tolerances: Mapping[str, Any] | None
) -> dict[str, Any]:
    params = dict(DEFAULT_TOLERANCES)
    for key in _THRESHOLD_KEYS:
        if key in baseline and baseline[key] is not None:
            params[key] = baseline[key]
    gate = baseline.get("gate")
    if isinstance(gate, Mapping):
        for key in _THRESHOLD_KEYS:
            if key in gate and gate[key] is not None:
                params[key] = gate[key]
    if tolerances:
        for key, value in tolerances.items():
            if value is not None:
                params[key] = value
    return params


def _check(
    name: str,
    passed: bool,
    *,
    actual: float,
    threshold: float | None,
    baseline: float | None = None,
    detail: str = "",
) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(passed),
        "actual": actual,
        "threshold": threshold,
        "baseline": baseline,
        "detail": detail,
    }


def evaluate_gate(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    *,
    tolerances: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare *candidate* against *baseline*; return a JSON-able gate report."""
    params = _resolve_thresholds(baseline, tolerances)
    checks: list[dict[str, Any]] = []

    # 1. Solve rate delta tolerance ----------------------------------------
    base_sr = _float_or(baseline.get("solve_rate"))
    cand_sr = _float_or(candidate.get("solve_rate"))
    solve_tolerance = _float_or(params.get("solve_rate_tolerance"), 0.02)
    sr_threshold = base_sr - solve_tolerance
    min_sr_raw = params.get("min_solve_rate")
    if min_sr_raw is not None:
        sr_threshold = max(sr_threshold, _float_or(min_sr_raw))
    sr_passed = cand_sr + 1e-12 >= sr_threshold
    checks.append(
        _check(
            "solve_rate",
            sr_passed,
            actual=cand_sr,
            threshold=sr_threshold,
            baseline=base_sr,
            detail=(
                f"delta={cand_sr - base_sr:+.4f} "
                f"(tolerance {solve_tolerance:.4f})"
            ),
        )
    )

    # 2. Verified success per Mtok floor / improvement ----------------------
    base_vs = baseline.get("verified_success_per_mtok")
    base_vs_num = (
        _float_or(base_vs)
        if isinstance(base_vs, (int, float)) and not isinstance(base_vs, bool)
        else None
    )
    cand_vs = _float_or(candidate.get("verified_success_per_mtok"))
    floor_raw = params.get("min_verified_success_per_mtok")
    rel_tol = _float_or(params.get("verified_success_relative_tolerance"), 0.05)
    if floor_raw is not None:
        vs_threshold = _float_or(floor_raw)
    elif base_vs_num is not None:
        vs_threshold = base_vs_num * (1.0 - rel_tol)
    else:
        vs_threshold = 0.0
    vs_passed = cand_vs + 1e-12 >= vs_threshold
    detail = f"floor={vs_threshold:.4f}"
    if params.get("require_verified_improvement") and base_vs_num is not None:
        if not (cand_vs > base_vs_num):
            vs_passed = False
        detail += f", improvement required over baseline={base_vs_num:.4f}"
    checks.append(
        _check(
            "verified_success_per_mtok",
            vs_passed,
            actual=cand_vs,
            threshold=vs_threshold,
            baseline=base_vs_num,
            detail=detail,
        )
    )

    # 3. Waste rate ceiling --------------------------------------------------
    cand_waste = _float_or(candidate.get("waste_rate"))
    ceiling_raw = params.get("max_waste_rate")
    ceiling = _float_or(ceiling_raw, 1.0) if ceiling_raw is not None else float("inf")
    waste_passed = cand_waste <= ceiling + 1e-12
    checks.append(
        _check(
            "waste_rate",
            waste_passed,
            actual=cand_waste,
            threshold=(None if ceiling == float("inf") else ceiling),
            baseline=(
                _float_or(baseline.get("waste_rate"))
                if "waste_rate" in baseline
                else None
            ),
            detail=f"max allowed waste_rate={ceiling}",
        )
    )

    regressions = [check for check in checks if not check["passed"]]
    passed = not regressions
    serializable_thresholds: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, float) and value == float("inf"):
            serializable_thresholds[key] = None
        else:
            serializable_thresholds[key] = value
    return {
        "passed": passed,
        "status": "pass" if passed else "regression",
        "checks": checks,
        "regressions": regressions,
        "thresholds": serializable_thresholds,
        "candidate": _subset(candidate),
        "baseline": _subset(baseline),
        "generated_at": pendulum.now("UTC").isoformat(),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return f"{value:.4f}"
    return str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a gate report as Markdown."""
    passed = bool(report.get("passed"))
    status = "PASS" if passed else "FAIL"
    lines = [
        f"# Benchmark Regression Gate: {status}",
        "",
        f"- Generated: {report.get('generated_at', '')}",
        f"- Status: **{status}**",
        "",
        "| Check | Status | Actual | Threshold | Baseline | Detail |",
        "|---|---|---|---|---|---|",
    ]
    for check in report.get("checks", []):
        check_status = "PASS" if check.get("passed") else "FAIL"
        detail = str(check.get("detail") or "").replace("|", "\\|")
        lines.append(
            "| {name} | {status} | {actual} | {threshold} | {baseline} | {detail} |".format(
                name=check.get("name", ""),
                status=check_status,
                actual=_fmt(check.get("actual")),
                threshold=_fmt(check.get("threshold")),
                baseline=_fmt(check.get("baseline")),
                detail=detail,
            )
        )
    regressions = report.get("regressions") or []
    lines.append("")
    if regressions:
        lines.append("## Regressions")
        lines.append("")
        for check in regressions:
            lines.append(
                f"- **{check.get('name')}**: actual={_fmt(check.get('actual'))} "
                f"threshold={_fmt(check.get('threshold'))} ({check.get('detail', '')})"
            )
    else:
        lines.append("No regressions detected.")
    lines.append("")
    return "\n".join(lines)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_gate_input(path: Path | str) -> dict[str, Any]:
    """Load a summary JSON file or build one from a runs directory."""
    raw = Path(path)
    if raw.is_dir():
        return build_summary(raw)
    data = orjson.loads(raw.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"{raw} must contain a JSON object")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark regression gate: compare candidate vs baseline."
    )
    parser.add_argument(
        "--candidate",
        required=True,
        help="Candidate summary JSON file or benchmark runs directory",
    )
    parser.add_argument(
        "--baseline",
        default=str(DEFAULT_BASELINE_PATH),
        help="Baseline summary JSON snapshot (default: tools/bench/baseline.json)",
    )
    parser.add_argument("--output-json", type=Path, help="Write JSON gate report here")
    parser.add_argument("--output-md", type=Path, help="Write Markdown gate report here")
    parser.add_argument("--solve-rate-tolerance", type=float, default=None)
    parser.add_argument("--min-verified-success-per-mtok", type=float, default=None)
    parser.add_argument("--max-waste-rate", type=float, default=None)
    parser.add_argument("--min-solve-rate", type=float, default=None)
    args = parser.parse_args(argv)

    tolerances: dict[str, Any] = {
        "solve_rate_tolerance": args.solve_rate_tolerance,
        "min_verified_success_per_mtok": args.min_verified_success_per_mtok,
        "max_waste_rate": args.max_waste_rate,
        "min_solve_rate": args.min_solve_rate,
    }
    try:
        candidate = load_gate_input(args.candidate)
    except (OSError, ValueError, orjson.JSONDecodeError) as exc:
        print(f"error: failed to load candidate {args.candidate}: {exc}", file=sys.stderr)
        return 2
    try:
        baseline = load_gate_input(args.baseline)
    except (OSError, ValueError, orjson.JSONDecodeError) as exc:
        print(f"error: failed to load baseline {args.baseline}: {exc}", file=sys.stderr)
        return 2

    report = evaluate_gate(candidate, baseline, tolerances=tolerances)
    markdown = render_markdown(report)
    if args.output_json is not None:
        _write_text(
            args.output_json,
            orjson.dumps(report, option=orjson.OPT_INDENT_2 | orjson.OPT_SORT_KEYS).decode(
                "utf-8"
            )
            + "\n",
        )
    if args.output_md is not None:
        _write_text(args.output_md, markdown)
    print(markdown)
    return 0 if report["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
