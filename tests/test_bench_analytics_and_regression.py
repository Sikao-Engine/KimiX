"""Tests for Phase 6 Part A evaluation analytics, waste/retrieval metrics,
regression gate, sample fixtures, and tests_ai manifest fixes (D6, §2.9)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import orjson
import pytest

from tools.bench.attribute_failures import (
    FailureLabel,
    build_attribution_report,
    classify_failure_heuristic,
)
from tools.bench.regression import (
    DEFAULT_BASELINE_PATH,
    build_summary,
    evaluate_gate,
    main as regression_main,
    render_markdown,
)
from tools.bench.report import (
    RunRecord,
    aggregate,
    build_budget_curve,
    build_config_matrix,
    compare_groups,
    stratify_records,
)
from tools.bench.run_bench import load_tasks
from tools.bench.waste_and_retrieval import (
    ABANDONED_RETRY_RATIO_THRESHOLD,
    analyze_run,
    analyze_runs,
    analyze_wire_events,
    compute_retrieval_quality,
    summarize_ledger_entries,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_AI_SCRIPTS = REPO_ROOT / "kimi-cli" / "tests_ai" / "scripts"
RUN_SMOKE = REPO_ROOT / "kimi-cli" / "tests_ai" / "accuracy_smoke" / "scripts" / "run_smoke.sh"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rec(
    task_id: str,
    run_idx: int = 0,
    *,
    solved: bool = False,
    steps: int = 1,
    input_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int | None = None,
    error_category: str | None = None,
    metadata: dict[str, Any] | None = None,
    config_snapshot: dict[str, Any] | None = None,
) -> RunRecord:
    return RunRecord(
        task_id,
        run_idx,
        solved=solved,
        steps=steps,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        elapsed_s=0.0,
        error_category=error_category,
        total_tokens=total_tokens,
        config_snapshot=config_snapshot,
        metadata=metadata,
    )


def _call_event(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Kosong-shaped wire ToolCall event."""
    return {
        "type": "ToolCall",
        "payload": {
            "type": "function",
            "id": call_id,
            "function": {
                "name": name,
                "arguments": orjson.dumps(arguments).decode("utf-8"),
            },
        },
    }


def _result_event(
    call_id: str,
    *,
    output: Any = "",
    message: str = "",
    is_error: bool = False,
) -> dict[str, Any]:
    return {
        "type": "ToolResult",
        "payload": {
            "tool_call_id": call_id,
            "return_value": {
                "is_error": is_error,
                "output": output,
                "message": message,
                "display": [],
            },
        },
    }


# ---------------------------------------------------------------------------
# §2.9 success-at-budget curves
# ---------------------------------------------------------------------------


def test_build_budget_curve_solved_at_budget() -> None:
    records = [
        _rec("t1", solved=True, input_tokens=300, output_tokens=200),  # total 500
        _rec("t2", solved=False, input_tokens=100, output_tokens=0),  # total 100
        _rec("t3", solved=True, total_tokens=2000),  # explicit total
        _rec("t4", solved=True, input_tokens=400, output_tokens=200),  # fallback 600
    ]
    curve = build_budget_curve(records, [100, 500, 1000, 2500])
    assert [point["budget"] for point in curve] == [100, 500, 1000, 2500]
    # 100: no solved run within budget (100 belongs to unsolved t2)
    assert curve[0]["solved"] == 0
    assert curve[0]["solve_rate"] == 0.0
    # 500: t1 only
    assert curve[1]["solved"] == 1
    assert curve[1]["solve_rate"] == pytest.approx(0.25)
    # 1000: t1 and t4
    assert curve[2]["solved"] == 2
    assert curve[2]["solve_rate"] == pytest.approx(0.5)
    # 2500: t1, t3, t4
    assert curve[3]["solved"] == 3
    assert curve[3]["solve_rate"] == pytest.approx(0.75)
    assert all(point["n_runs"] == 4 for point in curve)
    assert build_budget_curve([], [100]) == [
        {"budget": 100, "solved": 0, "n_runs": 0, "solve_rate": 0.0}
    ]


# ---------------------------------------------------------------------------
# §2.9 task stratification
# ---------------------------------------------------------------------------


def test_stratify_records_by_difficulty_and_unknown_field() -> None:
    records = [
        _rec("a", solved=True, total_tokens=100, metadata={"difficulty": "easy"}),
        _rec("b", solved=False, total_tokens=300, metadata={"difficulty": "easy"}),
        _rec("c", solved=True, total_tokens=1000, metadata={"difficulty": "hard"}),
        _rec("d", solved=False, total_tokens=50, metadata={}),
    ]
    strata = stratify_records(records, by="difficulty")
    assert set(strata) == {"easy", "hard", "unknown"}
    easy = strata["easy"]
    assert easy["n_runs"] == 2
    assert easy["n_solved"] == 1
    assert easy["solve_rate"] == pytest.approx(0.5)
    assert easy["avg_tokens"] == pytest.approx(200.0)
    assert easy["verified_success_per_token"] == pytest.approx(1 / 400)
    assert easy["verified_success_per_mtok"] == pytest.approx(2500.0)
    hard = strata["hard"]
    assert hard["solve_rate"] == pytest.approx(1.0)
    assert hard["verified_success_per_token"] == pytest.approx(1 / 1000)
    assert strata["unknown"]["solve_rate"] == 0.0

    by_category = stratify_records(
        [_rec("x", solved=True, total_tokens=10, metadata={"category": "bugfix"})],
        by="category",
    )
    assert by_category["bugfix"]["solve_rate"] == 1.0

    with pytest.raises(ValueError, match="unknown stratification field"):
        stratify_records(records, by="bogus")


# ---------------------------------------------------------------------------
# Config-matrix ablations + group ranking
# ---------------------------------------------------------------------------


def test_config_matrix_groups_feature_ablations() -> None:
    records = [
        _rec(
            "t1",
            solved=True,
            total_tokens=100,
            config_snapshot={
                "model": "m1",
                "features": {"verification_gate_enabled": True},
                "loop_control_overrides": {"context_pruning_enabled": True},
            },
        ),
        _rec(
            "t1",
            solved=False,
            total_tokens=300,
            config_snapshot={
                "model": "m1",
                "features": {"verification_gate_enabled": True},
                "loop_control_overrides": {"context_pruning_enabled": True},
            },
        ),
        _rec(
            "t1",
            solved=True,
            total_tokens=100,
            config_snapshot={
                "model": "m1",
                "features": {"verification_gate_enabled": False},
                "loop_control_overrides": {"context_pruning_enabled": False},
            },
        ),
        _rec("t2", solved=False, total_tokens=100),
    ]
    matrix = build_config_matrix(records)
    assert len(matrix) == 3
    enabled_sig = next(
        sig for sig in matrix if "features.verification_gate_enabled=True" in sig
    )
    disabled_sig = next(
        sig for sig in matrix if "features.verification_gate_enabled=False" in sig
    )
    assert "model=m1" in enabled_sig
    assert "loop_control_overrides.context_pruning_enabled=True" in enabled_sig
    assert matrix[enabled_sig]["n_runs"] == 2
    assert matrix[enabled_sig]["solve_rate"] == pytest.approx(0.5)
    assert matrix[disabled_sig]["n_runs"] == 1
    assert matrix[disabled_sig]["solve_rate"] == pytest.approx(1.0)
    assert "model=default" in next(sig for sig in matrix if "t2" not in sig and sig.startswith("model=default"))


def test_compare_groups_higher_solve_rate_at_equal_tokens_ranks_higher() -> None:
    groups = {
        "high": [
            _rec("t", i, solved=True, output_tokens=100) for i in range(2)
        ],
        "low": [
            _rec("t", i, solved=(i == 0), output_tokens=100) for i in range(2)
        ],
        "high_expensive": [
            _rec("t", i, solved=True, output_tokens=10_000) for i in range(2)
        ],
    }
    table = compare_groups(groups, seed=0)
    assert table["high"]["solve_rate"] == 1.0
    assert table["low"]["solve_rate"] == 0.5
    # Equal token cost -> strictly ordered by solve rate.
    assert table["high"]["avg_tokens"] == table["low"]["avg_tokens"] == 100.0
    assert table["high"]["cost_adjusted_solve_rate"] > table["low"]["cost_adjusted_solve_rate"]
    # Higher solve rate at much higher token cost can rank lower (cost-adjusted).
    assert (
        table["high_expensive"]["cost_adjusted_solve_rate"]
        < table["high"]["cost_adjusted_solve_rate"]
    )


# ---------------------------------------------------------------------------
# Retrieval quality metrics
# ---------------------------------------------------------------------------


def test_retrieval_quality_precision_recall_and_expansion() -> None:
    retrieval_records = [
        {
            "type": "retrieval_call",
            "tool": "read",
            "tokens_returned": 100,
            "bytes_returned": 400,
            "duplicate_read_saved_tokens": 0,
            "files_retrieved": ["a.py"],
        },
        {
            "type": "retrieval_call",
            "tool": "read",
            "tokens_returned": 200,
            "bytes_returned": 800,
            "duplicate_read_saved_tokens": 40,
            "files_retrieved": ["b.py"],
        },
        {
            "type": "retrieval_call",
            "tool": "grep",
            "tokens_returned": 50,
            "files_retrieved": ["c.py"],
        },
        {
            "type": "retrieval_call",
            "tool": "read",
            "tokens_returned": 10,
            "files_retrieved": ["a.py"],
            "extra": {"outline": True},
        },
        {
            "type": "turn_summary",
            "files_retrieved": ["a.py", "b.py", "c.py"],
            "files_subsequently_edited": ["a.py", "b.py"],
        },
    ]
    # Wire edit of an unrelated file d.py widens the edited set to {a, b, d}.
    wire_events = [
        _call_event("e1", "edit", {"file_path": "d.py", "old_string": "x", "new_string": "y"}),
        _result_event("e1", output="updated d.py"),
    ]
    quality = compute_retrieval_quality(retrieval_records, wire_events)
    assert quality["files_retrieved"] == ["a.py", "b.py", "c.py"]
    assert quality["files_edited"] == ["a.py", "b.py", "d.py"]
    assert quality["useful_files"] == ["a.py", "b.py"]
    assert quality["precision"] == pytest.approx(2 / 3)
    assert quality["recall"] == pytest.approx(2 / 3)
    assert quality["tokens_returned"] == 360
    assert quality["tokens_per_useful_file"] == pytest.approx(180.0)
    assert quality["read_calls"] == 3
    assert quality["duplicate_reads"] == 1
    assert quality["duplicate_read_rate"] == pytest.approx(1 / 3)
    assert quality["duplicate_read_saved_tokens"] == 40
    assert quality["expansion_rounds"] == 1


def test_retrieval_quality_wire_only_expansion_and_duplicate_fallback() -> None:
    events = [
        _call_event("r1", "read", {"file_path": "a.py", "symbol": "Foo.bar"}),
        _result_event("r1", output="def bar(): ..."),
        _call_event("r2", "read", {"file_path": "a.py"}),
        _result_event("r2", output="def bar(): ..."),
    ]
    quality = compute_retrieval_quality([], events)
    assert quality["expansion_rounds"] == 1
    assert quality["read_calls"] == 2
    assert quality["duplicate_reads"] == 1
    assert quality["duplicate_read_rate"] == pytest.approx(0.5)
    assert quality["precision"] == 0.0
    assert quality["recall"] == 0.0


# ---------------------------------------------------------------------------
# Waste detection
# ---------------------------------------------------------------------------


def test_waste_duplicate_unchanged_reads_and_edit_reset() -> None:
    events = [
        _call_event("c1", "read", {"file_path": "a.py"}),
        _result_event("c1", output="line1\nline2\n"),
        _call_event("c2", "read", {"file_path": "a.py"}),
        _result_event("c2", output="line1\nline2\n"),
        _call_event("c3", "edit", {"file_path": "a.py", "old_string": "line1", "new_string": "lineX"}),
        _result_event("c3", output="edited"),
        _call_event("c4", "read", {"file_path": "a.py"}),
        _result_event("c4", output="lineX\nline2\n"),
        _call_event("c5", "read", {"file_path": "a.py"}),
        _result_event("c5", output="lineX\nline2\n"),
    ]
    analysis = analyze_wire_events(events)
    assert analysis["read_calls"] == 4
    assert analysis["duplicate_unchanged_reads"] == 2
    assert analysis["duplicate_read_files"] == ["a.py"]
    assert analysis["edited_files"] == ["a.py"]

    # Cache-hit pointer reads are duplicates even on first occurrence.
    cache_events = [
        _call_event("c1", "read", {"file_path": "b.py"}),
        _result_event(
            "c1",
            output="<pointer>",
            message="File unchanged since turn 1 (deduplicated read; saved ~42 tokens). Path: b.py",
        ),
    ]
    cache_analysis = analyze_wire_events(cache_events)
    assert cache_analysis["duplicate_unchanged_reads"] == 1
    assert cache_analysis["duplicate_read_files"] == ["b.py"]


def test_waste_whole_file_rewrite_detection() -> None:
    old_lines = [f"line {i}" for i in range(20)]
    old_content = "\n".join(old_lines)
    mostly_same = old_content + "\nline 20"

    events = [
        _call_event("r1", "read", {"file_path": "x.py"}),
        _result_event("r1", output=old_content),
        _call_event("w1", "write", {"file_path": "x.py", "content": mostly_same}),
        _result_event("w1", output="wrote x.py"),
    ]
    analysis = analyze_wire_events(events)
    assert analysis["whole_file_rewrites"] == 1
    assert analysis["rewritten_files"] == ["x.py"]
    assert analysis["max_unchanged_line_ratio"] > 0.9

    # Line-numbered read output (real read tool format) is stripped before diffing.
    numbered = "\n".join(f"{i + 1:6d}\t{line}" for i, line in enumerate(old_lines))
    numbered_events = [
        _call_event("r1", "read", {"file_path": "y.py"}),
        _result_event("r1", output=numbered),
        _call_event("w1", "write", {"file_path": "y.py", "content": old_content}),
        _result_event("w1", output="wrote y.py"),
    ]
    numbered_analysis = analyze_wire_events(numbered_events)
    assert numbered_analysis["whole_file_rewrites"] == 1
    assert numbered_analysis["max_unchanged_line_ratio"] > 0.9

    # A genuine rewrite with fresh content is not flagged.
    fresh = "\n".join(f"brand new {i}" for i in range(20))
    fresh_events = [
        _call_event("r1", "read", {"file_path": "z.py"}),
        _result_event("r1", output=old_content),
        _call_event("w1", "write", {"file_path": "z.py", "content": fresh}),
        _result_event("w1", output="wrote z.py"),
    ]
    fresh_analysis = analyze_wire_events(fresh_events)
    assert fresh_analysis["whole_file_rewrites"] == 0
    assert fresh_analysis["max_unchanged_line_ratio"] == 0.0


def test_waste_repeated_tool_errors_threshold() -> None:
    def _errors(count: int) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for i in range(count):
            events.append(_call_event(f"c{i}", "bash", {"command": "pytest"}))
            events.append(
                _result_event(f"c{i}", is_error=True, message="Error: command failed with exit 1")
            )
        return events

    assert analyze_wire_events(_errors(2))["repeated_tool_errors"] == 0
    three = analyze_wire_events(_errors(3))
    assert three["repeated_tool_errors"] == 1
    assert three["repeated_error_calls"] == 3
    assert three["error_counts"]
    # Different errors do not form a repeated signature.
    mixed = _errors(3) + [
        _call_event("c9", "bash", {"command": "pytest"}),
        _result_event("c9", is_error=True, message="Error: a different failure"),
    ]
    assert analyze_wire_events(mixed)["repeated_tool_errors"] == 1


def test_waste_oversized_outputs_and_unproductive_subagents() -> None:
    huge = "x" * (16 * 1024 + 128)
    events = [
        _call_event("c1", "bash", {"command": "cat huge.log"}),
        _result_event("c1", output=huge),
        _call_event("c2", "bash", {"command": "cat filtered.log"}),
        _result_event("c2", output=huge + "\n[truncated 1000 chars]"),
    ]
    analysis = analyze_wire_events(events)
    assert analysis["oversized_outputs"] == 1
    assert analysis["oversized_tools"] == ["bash"]
    assert analysis["max_output_bytes"] > 16 * 1024

    subagent_events = [
        _call_event("s1", "subagent", {"description": "explore", "prompt": "look around"}),
        _result_event("s1", is_error=True, message="Error: subagent crashed"),
        _call_event("s2", "subagent", {"description": "explore", "prompt": "find bug"}),
        _result_event(
            "s2",
            output="Explored src/a.py:12 and found the bug in the parser.",
            message="done",
        ),
        _call_event("s3", "subagent", {"description": "explore", "prompt": "empty"}),
        _result_event("s3", output="", message=""),
    ]
    sub_analysis = analyze_wire_events(subagent_events)
    assert sub_analysis["subagent_calls"] == 3
    assert sub_analysis["unproductive_subagents"] == 2


def test_summarize_ledger_abandoned_retry_spend_ratio() -> None:
    entries = [
        # main call
        {"kind": "llm_call", "call_kind": "main", "input_other": 100, "output": 50},
        # retry (attempt 2 -> retry)
        {"kind": "llm_call", "call_kind": "retry", "attempt": 2, "input_other": 100, "output": 50},
        # failed abandoned call
        {"kind": "llm_call", "call_kind": "main", "input_other": 50, "output": 0, "success": False},
        # compaction call
        {"kind": "llm_call", "call_kind": "compaction", "input_other": 20, "output": 10},
        # subagent call
        {"kind": "llm_call", "call_kind": "subagent", "input_other": 40, "output": 10, "agent_id": "ag1"},
        # non-call record ignored
        {"kind": "_task_outcome", "verified_success": True},
    ]
    summary = summarize_ledger_entries(entries)
    assert summary["entries"] == 5
    assert summary["input_tokens"] == 100 + 100 + 50 + 20 + 40
    assert summary["output_tokens"] == 50 + 50 + 0 + 10 + 10
    assert summary["total_tokens"] == 430
    assert summary["retry_tokens"] == 150
    assert summary["failed_tokens"] == 50
    assert summary["abandoned_retry_tokens"] == 200
    assert summary["abandoned_retry_spend_ratio"] == pytest.approx(200 / 430)
    assert summary["compaction_tokens"] == 30
    assert summary["subagent_tokens"] == 50


def test_analyze_run_end_to_end_and_analyze_runs(tmp_path: Path) -> None:
    run_dir = tmp_path / "task-x" / "0"
    run_dir.mkdir(parents=True)
    # Real envelope-style wire.jsonl (timestamp + message envelope).
    wire_lines = [
        {"timestamp": 1.0, "message": _call_event("r1", "read", {"file_path": "a.py"})},
        {"timestamp": 1.1, "message": _result_event("r1", output="line1\nline2\n")},
        {"timestamp": 1.2, "message": _call_event("r2", "read", {"file_path": "a.py"})},
        {"timestamp": 1.3, "message": _result_event("r2", output="line1\nline2\n")},
        {"timestamp": 1.4, "message": _call_event("e1", "edit", {"file_path": "a.py", "old_string": "line1", "new_string": "L1"})},
        {"timestamp": 1.5, "message": _result_event("e1", output="ok")},
    ]
    (run_dir / "wire.jsonl").write_text(
        "\n".join(orjson.dumps(line).decode("utf-8") for line in wire_lines) + "\n",
        encoding="utf-8",
    )
    (run_dir / "retrieval_metrics.jsonl").write_text(
        "\n".join(
            orjson.dumps(record).decode("utf-8")
            for record in [
                {
                    "type": "retrieval_call",
                    "tool": "read",
                    "tokens_returned": 100,
                    "files_retrieved": ["a.py"],
                    "duplicate_read_saved_tokens": 0,
                },
                {
                    "type": "turn_summary",
                    "files_retrieved": ["a.py"],
                    "files_subsequently_edited": ["a.py"],
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (run_dir / "token_ledger.jsonl").write_text(
        "\n".join(
            orjson.dumps(entry).decode("utf-8")
            for entry in [
                {"kind": "llm_call", "call_kind": "main", "input_other": 100, "output": 50},
                {"kind": "llm_call", "call_kind": "retry", "attempt": 2, "input_other": 100, "output": 50},
                {"kind": "llm_call", "call_kind": "main", "input_other": 50, "output": 0, "success": False},
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    result = analyze_run(run_dir)
    # Wire duplicate read merged with retrieval metrics.
    assert result["waste"]["duplicate_unchanged_reads"] == 1
    assert result["waste_flags"]["duplicate_unchanged_reads"] is True
    assert result["retrieval"]["precision"] == pytest.approx(1.0)
    assert result["retrieval"]["recall"] == pytest.approx(1.0)
    assert result["retrieval"]["tokens_per_useful_file"] == pytest.approx(100.0)
    assert result["waste"]["abandoned_retry_spend_ratio"] == pytest.approx(200 / 350)
    assert result["waste_flags"]["abandoned_retry_spend"] is True
    assert result["has_waste"] is True
    assert ABANDONED_RETRY_RATIO_THRESHOLD <= result["waste"]["abandoned_retry_spend_ratio"]

    summary = analyze_runs(tmp_path)
    assert summary["n_runs"] == 1
    assert summary["waste"]["runs_with_waste"] == 1
    assert summary["waste"]["waste_rate"] == pytest.approx(1.0)
    assert summary["retrieval"]["precision"] == pytest.approx(1.0)
    assert summary["retrieval"]["expansion_rounds"] == 0


def test_analyze_runs_empty_and_clean_run(tmp_path: Path) -> None:
    assert analyze_runs(tmp_path / "missing")["n_runs"] == 0
    clean_dir = tmp_path / "clean" / "0"
    clean_dir.mkdir(parents=True)
    (clean_dir / "wire.jsonl").write_text(
        orjson.dumps(_call_event("c1", "read", {"file_path": "a.py"})).decode("utf-8")
        + "\n"
        + orjson.dumps(_result_event("c1", output="short output")).decode("utf-8")
        + "\n",
        encoding="utf-8",
    )
    summary = analyze_runs(tmp_path)
    assert summary["n_runs"] == 1
    assert summary["waste"]["waste_rate"] == 0.0
    assert summary["waste"]["runs_with_waste"] == 0


# ---------------------------------------------------------------------------
# Regression gate
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(orjson.dumps(data).decode("utf-8"), encoding="utf-8")
    return path


def test_regression_gate_pass_and_fail_exit_codes(tmp_path: Path) -> None:
    baseline = {
        "solve_rate": 0.5,
        "verified_success_per_mtok": 1000.0,
        "waste_rate": 0.1,
        "gate": {
            "solve_rate_tolerance": 0.02,
            "verified_success_relative_tolerance": 0.05,
            "min_verified_success_per_mtok": 800.0,
            "max_waste_rate": 0.25,
        },
    }
    baseline_path = _write_json(tmp_path / "baseline.json", baseline)
    passing = {
        "solve_rate": 0.49,
        "verified_success_per_mtok": 1000.0,
        "waste_rate": 0.2,
    }
    failing = {
        "solve_rate": 0.4,
        "verified_success_per_mtok": 500.0,
        "waste_rate": 0.5,
    }
    passing_path = _write_json(tmp_path / "passing.json", passing)
    failing_path = _write_json(tmp_path / "failing.json", failing)

    out_json = tmp_path / "gate_pass.json"
    out_md = tmp_path / "gate_pass.md"
    rc = regression_main(
        [
            "--candidate",
            str(passing_path),
            "--baseline",
            str(baseline_path),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    report = orjson.loads(out_json.read_bytes())
    assert report["passed"] is True
    assert report["status"] == "pass"
    assert report["regressions"] == []
    assert "Benchmark Regression Gate: PASS" in out_md.read_text(encoding="utf-8")

    fail_json = tmp_path / "gate_fail.json"
    fail_md = tmp_path / "gate_fail.md"
    rc = regression_main(
        [
            "--candidate",
            str(failing_path),
            "--baseline",
            str(baseline_path),
            "--output-json",
            str(fail_json),
            "--output-md",
            str(fail_md),
        ]
    )
    assert rc == 1
    fail_report = orjson.loads(fail_json.read_bytes())
    assert fail_report["passed"] is False
    assert fail_report["status"] == "regression"
    failed_names = {check["name"] for check in fail_report["regressions"]}
    assert failed_names == {"solve_rate", "verified_success_per_mtok", "waste_rate"}
    md_text = fail_md.read_text(encoding="utf-8")
    assert "Benchmark Regression Gate: FAIL" in md_text
    assert "Regressions" in md_text

    # Missing baseline / unreadable input -> usage error exit code 2.
    rc = regression_main(
        ["--candidate", str(passing_path), "--baseline", str(tmp_path / "nope.json")]
    )
    assert rc == 2


def test_regression_gate_tolerances_and_thresholds() -> None:
    baseline = {
        "solve_rate": 0.5,
        "verified_success_per_mtok": 1000.0,
        "waste_rate": 0.1,
        "gate": {"solve_rate_tolerance": 0.02, "max_waste_rate": 0.25},
    }
    # Drop within tolerance passes.
    report = evaluate_gate(
        {"solve_rate": 0.49, "verified_success_per_mtok": 1000.0, "waste_rate": 0.1},
        baseline,
    )
    assert report["passed"] is True
    # Drop beyond tolerance fails only solve_rate.
    report = evaluate_gate(
        {"solve_rate": 0.47, "verified_success_per_mtok": 1000.0, "waste_rate": 0.1},
        baseline,
    )
    assert report["passed"] is False
    assert [check["name"] for check in report["regressions"]] == ["solve_rate"]
    # Explicit CLI override of max waste rate.
    report = evaluate_gate(
        {"solve_rate": 0.5, "verified_success_per_mtok": 1000.0, "waste_rate": 0.3},
        {"solve_rate": 0.5, "verified_success_per_mtok": 1000.0, "waste_rate": 0.1},
        tolerances={"max_waste_rate": 0.5},
    )
    assert report["passed"] is True
    # Verified-success floor from baseline gate is respected.
    report = evaluate_gate(
        {"solve_rate": 0.5, "verified_success_per_mtok": 799.0, "waste_rate": 0.1},
        baseline,
    )
    assert report["passed"] is False
    assert [check["name"] for check in report["regressions"]] == [
        "verified_success_per_mtok"
    ]
    assert "Benchmark Regression Gate: FAIL" in render_markdown(report)


def test_regression_gate_build_summary_from_runs_dir(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    for task_id, run_idx, solved, input_tokens, output_tokens in [
        ("t1", 0, True, 50, 50),
        ("t2", 0, False, 200, 100),
    ]:
        run_dir = runs_dir / task_id / str(run_idx)
        run_dir.mkdir(parents=True)
        result = {
            "task_id": task_id,
            "run_idx": run_idx,
            "solved": solved,
            "steps": 2,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "elapsed_s": 0.1,
            "error_category": None if solved else "unsolved",
            "config_snapshot": {"model": "m1"},
            "metadata": {"difficulty": "easy"},
        }
        (run_dir / "result.json").write_bytes(orjson.dumps(result))
    summary = build_summary(runs_dir)
    assert summary["n_runs"] == 2
    assert summary["solve_rate"] == pytest.approx(0.5)
    assert summary["avg_total_tokens"] == pytest.approx(200.0)
    assert summary["verified_success_per_mtok"] == pytest.approx(1 / (400 / 1_000_000))
    assert summary["waste_rate"] == 0.0

    baseline = {
        "solve_rate": 0.5,
        "verified_success_per_mtok": summary["verified_success_per_mtok"],
        "waste_rate": 0.0,
        "gate": {"max_waste_rate": 0.25},
    }
    # Passing a runs directory directly as --candidate works end to end.
    baseline_path = _write_json(tmp_path / "base.json", baseline)
    rc = regression_main(["--candidate", str(runs_dir), "--baseline", str(baseline_path)])
    assert rc == 0


def test_default_baseline_snapshot_is_valid() -> None:
    assert DEFAULT_BASELINE_PATH.is_file()
    data = orjson.loads(DEFAULT_BASELINE_PATH.read_bytes())
    assert isinstance(data, dict)
    assert "solve_rate" in data
    assert "verified_success_per_mtok" in data
    assert "gate" in data and isinstance(data["gate"], dict)


# ---------------------------------------------------------------------------
# Sample fixture + attribution smoke
# ---------------------------------------------------------------------------


def test_sample_tasks_fixture_loadable() -> None:
    sample = REPO_ROOT / "tools" / "bench" / "sample_tasks.jsonl"
    tasks = load_tasks(sample)
    assert len(tasks) >= 4
    assert len({task.id for task in tasks}) == len(tasks)
    assert all(task.prompt and task.verify_command for task in tasks)
    assert len({task.difficulty for task in tasks}) >= 2
    assert len({task.language for task in tasks}) >= 2
    assert len({task.category for task in tasks}) >= 2
    assert any(task.setup_commands for task in tasks)
    assert any(task.token_budget for task in tasks)


def test_attribute_runs_and_attribution_report_roundtrip() -> None:
    labels = [
        FailureLabel("task-a", 0, "verification", 0.7, "verification failed"),
        FailureLabel("task-a", 1, "execution", 1.0, "error_category=crash"),
        FailureLabel("task-b", 0, "coherence", 0.34, ""),
    ]
    report = build_attribution_report(labels)
    assert report["total_failed_runs"] == 3
    assert report["overall_categories"] == {"coherence": 1, "execution": 1, "verification": 1}
    assert report["per_task"]["task-a"]["total_failures"] == 2
    assert report["per_task"]["task-b"]["categories"] == {"coherence": 1}
    # Crash result short-circuits as execution/1.0.
    category, confidence, evidence = classify_failure_heuristic(
        {"error_category": "crash", "verify_output_tail": ""}
    )
    assert category == "execution"
    assert confidence == 1.0
    assert evidence


# ---------------------------------------------------------------------------
# D6: tests_ai manifests + run_smoke.sh instrumentation
# ---------------------------------------------------------------------------


def test_tests_ai_manifests_load_and_tools_resolve() -> None:
    from kimi_cli.agentspec import load_agent_spec
    from kimi_cli.tools import resolve_tool_class

    main_path = TESTS_AI_SCRIPTS / "main.yaml"
    worker_path = TESTS_AI_SCRIPTS / "worker.yaml"
    main_spec = load_agent_spec(main_path)
    worker_spec = load_agent_spec(worker_path)

    assert "kimi_cli.tools.agent:Agent" in main_spec.tools
    assert "kimi_cli.tools.todo:todo_list" in main_spec.tools
    assert "kimi_cli.tools.multiagent:Task" not in main_spec.tools
    assert "kimi_cli.tools.todo:TodoList" not in main_spec.tools
    assert "kimi_cli.tools.todo:todo_list" in worker_spec.tools
    assert "kimi_cli.tools.todo:TodoList" not in worker_spec.tools

    role = main_spec.system_prompt_args.get("ROLE_ADDITIONAL", "")
    assert "via Agent tool" in role
    assert "via Task tool" not in role

    for spec in (main_spec, worker_spec):
        assert spec.tools, "manifest declares no tools"
        for entry in spec.tools:
            module_name, sep, attr = entry.rpartition(":")
            assert sep and module_name and attr, f"invalid tool entry {entry!r}"
            module = importlib.import_module(module_name)
            resolved = resolve_tool_class(module, attr)
            assert resolved is not None, f"tool entry {entry!r} did not resolve"
    agent_module = importlib.import_module("kimi_cli.tools.agent")
    agent_cls = resolve_tool_class(agent_module, "Agent")
    assert agent_cls is not None and agent_cls.name == "subagent"

    assert "worker" in main_spec.subagents
    worker_ref = main_spec.subagents["worker"]
    assert worker_ref.path.exists(), f"missing worker subagent file {worker_ref.path}"
    loaded_worker = load_agent_spec(worker_ref.path)
    assert loaded_worker.tools == worker_spec.tools


def test_run_smoke_sh_declares_token_columns() -> None:
    text = RUN_SMOKE.read_text(encoding="utf-8")
    header_line = next(
        line for line in text.splitlines() if "task\\treward_mean\\tn_errors" in line
    )
    columns = header_line.split('"', 1)[1].rsplit('"', 1)[0].split("\\t")
    assert columns == [
        "task",
        "reward_mean",
        "n_errors",
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "total_tokens",
        "verified_success_per_mtok",
        "job_dir",
        "result_json",
    ]
    assert "token_ledger.jsonl" in text
    assert "llm_call" in text
    assert "verified_success_per_mtok" in text


def test_run_smoke_sh_python_collector_parses_result_and_ledger(tmp_path: Path) -> None:
    text = RUN_SMOKE.read_text(encoding="utf-8")
    start_marker = "<<'PY'\n"
    end_marker = "\nPY\n"
    start = text.index(start_marker) + len(start_marker)
    end = text.index(end_marker, start)
    collector = tmp_path / "collector.py"
    collector.write_text(text[start:end] + "\n", encoding="utf-8")

    job_dir = tmp_path / "job-20260101"
    trial_dir = job_dir / "trial-0" / "agent"
    trial_dir.mkdir(parents=True)
    (job_dir / "result.json").write_text(
        orjson.dumps(
            {
                "stats": {
                    "evals": {
                        "accuracy": {
                            "metrics": [{"mean": 0.5}],
                            "n_errors": 0,
                        }
                    }
                }
            }
        ).decode("utf-8"),
        encoding="utf-8",
    )
    ledger_entries = [
        {
            "kind": "llm_call",
            "call_kind": "main",
            "input_other": 100,
            "output": 50,
            "input_cache_read": 0,
        },
        {
            "kind": "llm_call",
            "call_kind": "subagent",
            "input_other": 300,
            "output": 50,
            "input_cache_read": 100,
        },
        {"kind": "_task_outcome", "verified_success": True},
    ]
    (trial_dir / "token_ledger.jsonl").write_text(
        "\n".join(orjson.dumps(entry).decode("utf-8") for entry in ledger_entries) + "\n",
        encoding="utf-8",
    )
    tsv = tmp_path / "summary.tsv"
    tsv.write_text("", encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(collector), "task-x", str(job_dir), str(tsv)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    row = tsv.read_text(encoding="utf-8").strip().split("\t")
    assert len(row) == 10
    task, reward, n_errors, inp, out, cache_read, total, eff, job, result_json = row
    assert task == "task-x"
    assert reward == "0.5"
    assert n_errors == "0"
    assert inp == "500"
    assert out == "100"
    assert cache_read == "100"
    assert total == "600"
    assert float(eff) == pytest.approx(0.5 * 1_000_000 / 600)
    assert job == str(job_dir)
    assert result_json == str(job_dir / "result.json")

    # Without a ledger the token columns stay blank instead of failing.
    job_dir_no_ledger = tmp_path / "job-no-ledger"
    job_dir_no_ledger.mkdir()
    (job_dir_no_ledger / "result.json").write_text(
        orjson.dumps({"stats": {"n_errors": 1}}).decode("utf-8"), encoding="utf-8"
    )
    tsv2 = tmp_path / "summary2.tsv"
    tsv2.write_text("", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(collector), "task-y", str(job_dir_no_ledger), str(tsv2)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    row2 = tsv2.read_text(encoding="utf-8").strip().split("\t")
    assert len(row2) == 10
    assert row2[0] == "task-y"
    assert row2[2] == "1"
    assert row2[3:8] == ["", "", "", "", ""]


# ---------------------------------------------------------------------------
# Aggregate sanity (report module integration with new analytics)
# ---------------------------------------------------------------------------


def test_aggregate_includes_feature_triggers(tmp_path: Path) -> None:
    wire_dir = tmp_path / "t1" / "0"
    wire_dir.mkdir(parents=True)
    (wire_dir / "wire.jsonl").write_text(
        "verification failed\ncontext compaction applied\n", encoding="utf-8"
    )
    records = [
        _rec("t1", 0, solved=True, total_tokens=100),
        _rec("t1", 1, solved=False, total_tokens=300),
    ]
    report = aggregate(records, runs_dir=tmp_path, seed=0)
    assert report.n_runs == 2
    assert report.solve_rate == pytest.approx(0.5)
    assert report.verified_success_per_mtok == pytest.approx(1 / (400 / 1_000_000))
    assert report.feature_triggers["verification_nudge"] >= 1
    assert report.feature_triggers["compaction"] >= 1
    as_dict = report.to_dict()
    assert as_dict["solve_rate"] == report.solve_rate


def test_read_token_ledger_file_summary(tmp_path: Path) -> None:
    from tools.bench.ledger import read_token_ledger

    path = tmp_path / "token_ledger.jsonl"
    entries = [
        {"kind": "llm_call", "call_kind": "main", "input_other": 100, "output": 50},
        {
            "kind": "llm_call",
            "call_kind": "retry",
            "attempt": 2,
            "input_other": 200,
            "output": 0,
        },
        {"kind": "_task_outcome", "verified_success": True},
    ]
    path.write_text(
        "\n".join(orjson.dumps(entry).decode("utf-8") for entry in entries) + "\n",
        encoding="utf-8",
    )
    summary = read_token_ledger(path)
    assert summary["entries"] == 2
    assert summary["total_tokens"] == 350
    assert summary["retry_tokens"] == 200
    assert read_token_ledger(tmp_path / "missing.jsonl")["entries"] == 0
