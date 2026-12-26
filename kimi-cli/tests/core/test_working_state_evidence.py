"""File, task and process evidence must have distinct scopes."""

from pathlib import Path

import orjson
import pytest

from kimi_cli.soul.working_state import WorkingStateStore
from kimi_cli.subagents.handoff import build_structured_handoff


def test_unscoped_checks_do_not_infer_coverage_from_names() -> None:
    state = WorkingStateStore()
    state.record_edit("alpha.py")
    state.record_edit("beta.py")
    for cmd, code in (("pytest test_alpha.py", 0), ("pytest test_beta.py", 1)):
        state.record_check(cmd, code)
        assert all(f["verification_status"] == "untested" for f in state.changed_files.values())
        assert "verified)" not in state.handoff_summary()
    assert [c["passed"] for c in state.checks] == [True, False]
    assert len(state.blockers) == 1


def test_independent_checks_round_trip_and_reject_late_results(tmp_path: Path) -> None:
    state = WorkingStateStore(tmp_path, work_dir=tmp_path)
    state.begin_turn("turn-1")
    state.record_edit("alpha.py")
    state.record_edit("beta.py")
    versions = state.file_versions()
    state.record_check(
        "pytest test_alpha.py",
        0,
        covered_files=[tmp_path / "alpha.py"],
        scope_source="coverage",
        file_versions=versions,
        test_count=2,
    )
    state.record_check(
        "pytest test_beta.py",
        1,
        covered_files=["./beta.py"],
        scope_source="target",
        file_versions=versions,
    )
    state = WorkingStateStore(tmp_path, work_dir=tmp_path)
    assert state.file_versions() == versions
    assert state.checks[0]["file_versions"] == {"alpha.py": versions["alpha.py"]}
    assert state.checks[0]["turn_id"] == "turn-1"
    assert state.checks[0]["test_count"] == 2
    assert state.checks[1]["covered_files"] == ["beta.py"]
    assert state.checks[1]["scope_source"] == "target"
    assert "Scope (target): beta.py" in state.handoff_summary()
    assert state.changed_files["alpha.py"]["last_verified_ok"] is True
    assert state.changed_files["beta.py"]["last_verified_ok"] is False
    assert "alpha.py` (1 edits, verified)" in state.handoff_summary()
    assert "beta.py` (1 edits, failed)" in state.handoff_summary()

    state.record_edit("beta.py")
    state.record_check("pytest test_beta.py", 0, covered_files=["beta.py"], file_versions=versions)
    assert state.checks[-1]["stale"]
    assert len(state.blockers) == 1  # a late pass cannot clear the failure
    assert "beta.py` (2 edits, stale)" in state.handoff_summary()
    assert state.changed_files["alpha.py"]["last_verified_ok"] is True
    state.record_check("pytest test_beta.py", 0, covered_files=["beta.py"])
    assert not state.changed_files["beta.py"]["last_verified_ok"]  # no version evidence
    state.record_check(
        "pytest test_beta.py", 0, covered_files=["beta.py"], file_versions=state.file_versions()
    )
    assert state.snapshot()["changed_files"]["beta.py"]["last_verified_ok"] is True
    assert not state.blockers


def test_overlapping_scopes_keep_unresolved_failures() -> None:
    state = WorkingStateStore()
    state.record_edit("alpha.py")
    state.record_edit("beta.py")
    versions = state.file_versions()
    state.record_check("pytest test_a", 1, covered_files=["alpha.py"], file_versions=versions)
    state.record_check("pytest", 0, covered_files=versions, file_versions=versions)
    assert state.changed_files["alpha.py"]["verification_status"] == "failed"
    assert state.changed_files["beta.py"]["verification_status"] == "verified"
    state.record_check("pytest test_a", 0, covered_files=["alpha.py"], file_versions=versions)
    assert state.changed_files["alpha.py"]["verification_status"] == "verified"
    state.record_edit("beta.py")
    state.record_check("pytest", 1, covered_files=versions, file_versions=versions)
    assert state.changed_files["alpha.py"]["verification_status"] == "failed"
    assert state.changed_files["beta.py"]["verification_status"] == "stale"


def test_single_path_scope_does_not_select_individual_characters() -> None:
    state = WorkingStateStore()
    state.record_edit("a")
    state.record_edit("alpha.py")
    state.record_check(
        "pytest alpha.py", 0, covered_files="alpha.py", file_versions=state.file_versions()
    )
    assert state.changed_files["alpha.py"]["verification_status"] == "verified"
    assert state.changed_files["a"]["verification_status"] == "untested"


@pytest.mark.parametrize("legacy_bool", [True, False])
def test_legacy_state_has_no_confirmed_scope(tmp_path: Path, legacy_bool: bool) -> None:
    path = tmp_path / "working_state.json"
    path.write_bytes(
        orjson.dumps(
            {
                "version": 1,
                "changed_files": {"a": {"edits": 2, "last_verified_ok": legacy_bool}},
                "checks": [{"cmd": "pytest", "exit_code": 0, "passed": True}],
            }
        )
    )
    state = WorkingStateStore(tmp_path)
    assert state.changed_files["a"]["last_verified_ok"] is legacy_bool
    assert "unknown" in state.handoff_summary()
    assert "verified)" not in state.handoff_summary()
    assert "covered_files" not in state.checks[0]
    handoff = build_structured_handoff(final_response="Done", working_state=state)
    assert handoff.confidence != "high"
    assert any("unknown" in risk for risk in handoff.remaining_questions_or_risks)


def test_inconclusive_and_incidental_failures_are_not_verification_failures(tmp_path: Path) -> None:
    state = WorkingStateStore(tmp_path)
    state.record_edit("alpha.py")
    state.record_check("grep [ data", 2, verification=False)
    assert not state.checks
    state.record_check("pytest tests/empty", 0, test_count=0)
    assert state.checks[-1]["inconclusive"]
    state.record_check(
        "pytest",
        0,
        inconclusive=True,
        test_count=0,
        covered_files=["alpha.py"],
        file_versions=state.file_versions(),
    )
    state = WorkingStateStore(tmp_path)
    assert state.tool_errors[0]["exit_code"] == 2
    assert not state.blockers
    assert state.checks[-1]["passed"] is False
    assert "INCONCLUSIVE" in state.handoff_summary()
    assert "FAIL" not in state.render_anchor()
    assert state.changed_files["alpha.py"]["verification_status"] == "untested"
    handoff = build_structured_handoff(final_response="Done", working_state=state)
    assert any("Inconclusive check" in risk for risk in handoff.remaining_questions_or_risks)


def test_revision_and_turn_boundaries(tmp_path: Path) -> None:
    state = WorkingStateStore(tmp_path)
    state.begin_turn("one")
    state.record_edit("a")
    rev = state.edit_revision
    state.record_edit("a")
    state.record_check("pytest", 0, edit_revision=rev)
    assert state.checks[-1]["stale"]
    assert state.edit_revision > rev
    versions = state.file_versions()
    state.record_check("pytest", 0, covered_files=["a"], file_versions=versions)
    assert state.changed_files["a"]["verification_status"] == "verified"
    state.note_unscoped_edit()
    state.record_check("pytest", 0, covered_files=["a"], file_versions=versions)
    assert state.checks[-1]["stale"]
    assert state.changed_files["a"]["verification_status"] == "stale"
    state = WorkingStateStore(tmp_path)
    assert state.edit_revision > rev + 1
    assert state.changed_files["a"]["turn_id"] == "one"
    for _ in range(51):
        state.record_check("pytest", 0)
    assert state.snapshot()["dropped_turn_checks"]
    state.begin_turn("two")
    state.note_unscoped_edit()
    assert state.changed_files["a"]["turn_id"] == "one"
    state.record_check("pytest", 0)
    assert not state.dropped_turn_checks
    assert state.checks[-1]["turn_id"] == "two"


def test_check_identity_is_independent_of_short_display() -> None:
    state = WorkingStateStore()
    state.record_edit("alpha.py")
    prefix = "pytest " + "long_path/" * 40
    state.record_check(
        prefix + "a", 1, covered_files=["alpha.py"], file_versions=state.file_versions()
    )
    state.record_check(
        prefix + "b", 0, covered_files=["alpha.py"], file_versions=state.file_versions()
    )
    first, second = state.checks
    assert first["cmd"] == second["cmd"]
    assert first["command_id"] != second["command_id"]
    assert state.changed_files["alpha.py"]["verification_status"] == "failed"
    assert state.blockers[0]["key"] == first["command_id"]
