"""Tests for the deterministic goal guards (Option E)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kimi_cli.repo import test_impact
from kimi_cli.soul.goal_guards import (
    GuardFinding,
    check_claims_vs_evidence,
    check_diff_anti_reward_hacking,
    check_impacted_tests,
    render_guard_findings,
    run_goal_guards,
)


def _analysis(**kwargs: Any) -> Any:
    defaults: dict[str, Any] = {
        "has_code_edits": False,
        "edited_paths": (),
        "code_edited_paths": (),
        "passing_verifications": [],
        "active_failing_verifications": [],
        "has_verification_after_last_edit": False,
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def test_guard_finding_to_dict() -> None:
    finding = GuardFinding(
        kind="unverified_pass_claim",
        severity="high",
        message="msg",
        evidence="ev",
        path="a.py",
        line=3,
    )
    assert finding.to_dict() == {
        "kind": "unverified_pass_claim",
        "severity": "high",
        "message": "msg",
        "evidence": "ev",
        "path": "a.py",
        "line": 3,
    }


def test_empty_text_and_pass_claim_detection() -> None:
    assert check_claims_vs_evidence("", None) == []
    assert check_claims_vs_evidence("   \n ", None) == []

    findings = check_claims_vs_evidence(
        "All tests pass! pytest passed and build succeeded.", None
    )
    pass_findings = [f for f in findings if f.kind == "unverified_pass_claim"]
    assert len(pass_findings) == 1
    assert pass_findings[0].severity == "high"
    assert "All tests pass" in pass_findings[0].evidence


def test_pass_claim_chinese_detection() -> None:
    findings = check_claims_vs_evidence("所有测试均已通过。", None)
    assert any(f.kind == "unverified_pass_claim" for f in findings)
    findings = check_claims_vs_evidence("构建成功，验证通过。", None)
    assert len([f for f in findings if f.kind == "unverified_pass_claim"]) == 1


@pytest.mark.parametrize(
    "text",
    [
        "Tests did not pass.",
        "The tests should pass once CI runs.",
        "Tests will pass after the fix.",
        "Tests would pass if the mock were updated.",
        "Once the build is fixed, all tests pass.",
        "This result is unverified: tests pass.",
        "测试未通过。",
        "测试未能通过。",
        "如果环境正确，所有测试才能通过。",
        "预计测试通过。",
        "2 passed, 1 failed.",
    ],
)
def test_negated_or_conditional_pass_claims_ignored(text: str) -> None:
    findings = check_claims_vs_evidence(text, None)
    assert not any(f.kind == "unverified_pass_claim" for f in findings)


def test_pass_claim_backed_only_with_evidence() -> None:
    backed = _analysis(
        has_code_edits=True,
        has_verification_after_last_edit=True,
        passing_verifications=[SimpleNamespace(command="pytest", passed=True)],
        active_failing_verifications=[],
    )
    assert check_claims_vs_evidence("All tests pass.", backed) == []

    stale = _analysis(
        has_code_edits=True,
        has_verification_after_last_edit=False,
        passing_verifications=[SimpleNamespace(command="pytest", passed=True)],
        active_failing_verifications=[],
    )
    findings = check_claims_vs_evidence("All tests pass.", stale)
    assert [f.kind for f in findings] == ["unverified_pass_claim"]
    assert "after the last code edit" in findings[0].message

    failing = _analysis(
        has_code_edits=True,
        has_verification_after_last_edit=True,
        passing_verifications=[SimpleNamespace(command="pytest", passed=True)],
        active_failing_verifications=[SimpleNamespace(command="pytest")],
    )
    findings = check_claims_vs_evidence("All tests pass.", failing)
    assert [f.kind for f in findings] == ["unverified_pass_claim"]

    no_code_edits = _analysis(passing_verifications=[SimpleNamespace(command="pytest")])
    assert check_claims_vs_evidence("All tests pass.", no_code_edits) == []


def test_unverified_edit_claim_matching_and_cap() -> None:
    analysis = _analysis(
        edited_paths=("src/foo.py",),
        code_edited_paths=("src/foo.py",),
    )
    findings = check_claims_vs_evidence(
        "Updated `src/foo.py` and created bar/README.md.",
        analysis,
    )
    edit_findings = [f for f in findings if f.kind == "unverified_edit_claim"]
    assert len(edit_findings) == 1
    assert edit_findings[0].path == "bar/README.md"
    assert edit_findings[0].severity == "high"

    # Artifact path (absolute) matches relative claimed suffix.
    findings = check_claims_vs_evidence(
        "Modified src/foo.py.",
        None,
        edit_artifacts=[{"path": "C:/work/src/foo.py", "unified_diff": ""}],
    )
    assert not any(f.kind == "unverified_edit_claim" for f in findings)

    # Chinese edit claim.
    findings = check_claims_vs_evidence("已修改 `src/foo.py`。", None)
    assert [f.kind for f in findings] == ["unverified_edit_claim"]

    # Bare basename matches an edited path's basename.
    findings = check_claims_vs_evidence(
        "Edited foo.py.", _analysis(edited_paths=("src/foo.py",))
    )
    assert not any(f.kind == "unverified_edit_claim" for f in findings)

    # Cap at 5 edit-claim findings.
    text = " ".join(f"created a/file{i}.py" for i in range(8))
    findings = check_claims_vs_evidence(text, None)
    assert len([f for f in findings if f.kind == "unverified_edit_claim"]) == 5

    # URLs are ignored; bare words without extension are ignored.
    assert check_claims_vs_evidence("Updated https://x/y.py and edited foo", None) == []


def test_file_and_line_reference_checks(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "exists.py").write_text("a\nb\nc\n", encoding="utf-8")

    text = (
        "See `src/exists.py:2`, `src/missing.py:10`, `src/exists.py:99`, "
        "`src/exists.py:0`, `https://x/y.py`, `src/*.py`, `/tmp/foo.py`, "
        "`../outside/x.py`."
    )
    findings = check_claims_vs_evidence(text, None, work_dir=tmp_path)
    kinds = {(f.kind, f.path, f.line) for f in findings}
    assert ("missing_file_reference", "src/missing.py", 10) in kinds
    assert ("invalid_line_reference", "src/exists.py", 99) in kinds
    assert ("invalid_line_reference", "src/exists.py", 0) in kinds
    assert all(f.path not in ("/tmp/foo.py", "../outside/x.py") for f in findings)
    assert all(f.severity == "medium" for f in findings)

    # Read paths and edited paths suppress file-reference findings.
    findings = check_claims_vs_evidence(
        "See `src/missing.py:10`",
        None,
        read_paths=("src/missing.py",),
        work_dir=tmp_path,
    )
    assert not any(f.kind == "missing_file_reference" for f in findings)

    findings = check_claims_vs_evidence(
        "See `src/missing.py`",
        _analysis(edited_paths=("src/missing.py",)),
        work_dir=tmp_path,
    )
    assert not any(f.kind == "missing_file_reference" for f in findings)

    # Without an existing work_dir no reference checks run.
    assert check_claims_vs_evidence(
        "See `src/missing.py:10`", None, work_dir=None
    ) == []


def test_file_reference_cap(tmp_path: Path) -> None:
    text = " ".join(f"`src/missing{i}.py:1`" for i in range(9))
    findings = check_claims_vs_evidence(text, None, work_dir=tmp_path)
    ref_findings = [
        f for f in findings if f.kind in ("missing_file_reference", "invalid_line_reference")
    ]
    assert len(ref_findings) == 5


def test_diff_test_skip_and_weakened() -> None:
    diff = """--- a/tests/test_foo.py
+++ b/tests/test_foo.py
@@ -1,5 +1,5 @@
+@pytest.mark.skip
 def test_kept():
-    assert a == 1
+    assert a == 2
-def test_gone():
-    assert b == 2
-    assert c == 3
+def test_kept_again():
+    assert d == 4
"""
    findings = check_diff_anti_reward_hacking(
        [{"path": "tests/test_foo.py", "unified_diff": diff}]
    )
    kinds = [f.kind for f in findings]
    assert "test_skip_added" in kinds
    assert "test_weakened" in kinds
    assert any("test_gone" in f.message for f in findings if f.kind == "test_weakened")
    skip = next(f for f in findings if f.kind == "test_skip_added")
    assert skip.severity == "high"
    assert skip.line == 1


def test_diff_assertion_replacement_is_not_weakened() -> None:
    diff = """--- a/tests/test_a.py
+++ b/tests/test_a.py
@@ -1,2 +1,2 @@
 def test_a():
-    assert a == 1
+    assert a == 2
"""
    findings = check_diff_anti_reward_hacking(
        [{"path": "tests/test_a.py", "unified_diff": diff}]
    )
    assert findings == []


def test_diff_suppressions_and_config() -> None:
    diff = """--- a/src/mod.py
+++ b/src/mod.py
@@ -1,2 +1,7 @@
 def f():
+    # type: ignore
+    try:
+        pass
+    except Exception:
+        pass
+    # noqa
"""
    findings = check_diff_anti_reward_hacking(
        [{"path": "src/mod.py", "unified_diff": diff}]
    )
    suppressed = [f for f in findings if f.kind == "lint_or_error_suppressed"]
    assert len(suppressed) == 3
    assert all(f.severity == "medium" for f in suppressed)
    assert any("except" in f.message for f in suppressed)

    cfg_diff = """--- a/.kimix/config.json
+++ b/.kimix/config.json
@@ -1,2 +1,2 @@
-  "verify_commands": ["pytest"]
+  "verify_commands": []
"""
    findings = check_diff_anti_reward_hacking(
        [{"path": ".kimix/config.json", "unified_diff": cfg_diff}]
    )
    assert [f.kind for f in findings] == ["verify_config_modified"]
    assert findings[0].severity == "high"


def test_impacted_tests_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_select(root: Any, changed: Any, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            fallback=False,
            test_files=["tests/test_a.py"],
            suggested_commands=["pytest tests/test_a.py", "pytest -q"],
        )

    monkeypatch.setattr(test_impact, "select_impacted_tests", fake_select)
    analysis = _analysis(
        has_code_edits=True,
        code_edited_paths=("src/a.py",),
        passing_verifications=[SimpleNamespace(command="pytest tests/test_b.py", passed=True)],
    )
    findings = check_impacted_tests(analysis, work_dir=tmp_path)
    assert [f.kind for f in findings] == ["impacted_test_not_run"]
    assert findings[0].severity == "medium"
    assert findings[0].evidence == "pytest tests/test_a.py, pytest -q"

    covered = _analysis(
        has_code_edits=True,
        code_edited_paths=("src/a.py",),
        passing_verifications=[SimpleNamespace(command="pytest tests/test_a.py", passed=True)],
    )
    assert check_impacted_tests(covered, work_dir=tmp_path) == []

    whole_suite = _analysis(
        has_code_edits=True,
        code_edited_paths=("src/a.py",),
        passing_verifications=[SimpleNamespace(command="pytest -q", passed=True)],
    )
    assert check_impacted_tests(whole_suite, work_dir=tmp_path) == []

    monkeypatch.setattr(
        test_impact,
        "select_impacted_tests",
        lambda root, changed, **_kwargs: SimpleNamespace(
            fallback=True, test_files=[], suggested_commands=[]
        ),
    )
    assert check_impacted_tests(analysis, work_dir=tmp_path) == []


def test_run_goal_guards_and_render(tmp_path: Path) -> None:
    artifact = {
        "path": "tests/test_x.py",
        "unified_diff": (
            "--- a/tests/test_x.py\n"
            "+++ b/tests/test_x.py\n"
            "@@ -1,1 +1,2 @@\n"
            "+@pytest.mark.skip\n"
            " def test_x():\n"
        ),
    }
    findings = run_goal_guards(
        "All tests pass. Updated tests/test_x.py.",
        None,
        edit_artifacts=[artifact],
        work_dir=tmp_path,
        include_impact=False,
    )
    kinds = {f.kind for f in findings}
    assert "unverified_pass_claim" in kinds
    assert "test_skip_added" in kinds
    # tests/test_x.py is in the edit artifacts, so no unverified edit claim.
    assert "unverified_edit_claim" not in kinds

    rendered = render_guard_findings(findings)
    assert "unverified_pass_claim" in rendered
    assert "test_skip_added" in rendered

    high_only = render_guard_findings(findings, only_high=True)
    assert "high" in high_only
    assert "medium" not in high_only

    mapping_render = render_guard_findings(
        [
            {
                "kind": "missing_file_reference",
                "severity": "medium",
                "message": "missing",
                "path": "src/x.py",
                "line": 4,
            }
        ]
    )
    assert "missing_file_reference" in mapping_render
    assert "src/x.py:4" in mapping_render
    assert render_guard_findings([]) == ""
