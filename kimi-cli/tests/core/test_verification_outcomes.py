"""Turn outcome and shell evidence regressions (K01, K09 and K17)."""

from __future__ import annotations

from types import SimpleNamespace

import orjson
import pytest

from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.token_ledger import TaskTokenLedger
from kimi_cli.soul.verification_classifier import is_shell_verification_command
from kimi_cli.soul.verification_gate import VerificationGate
from kimi_cli.soul.working_state import WorkingStateStore
from kosong.message import Message, ToolCall


@pytest.mark.parametrize(
    "cmd",
    [
        "cmd /c pytest -q",
        'CMD.EXE /D /S /C "python -m unittest test_demo"',
        "cmd //c mvn.cmd -o -B test -pl gson -Dtest=ReaderTest",
        "cmd //c gradle test",
        r'"C:\Windows\System32\cmd.exe" /c "C:\测试 项目\pytest.exe" -q',
        r'cmd /d /s /c ""D:\项目 目录\mvn.cmd" -f "test dir\pom.xml" test"',
        r"""cmd //c '"D:\项目 目录\python.exe" -m unittest test_probe'""",
        'cmd /c "pytest -k \\"foo and bar\\""',
        "cmd /c call mvnw.cmd -DskipTests=false verify",
    ],
)
def test_windows_test_entry_points(cmd):
    assert is_shell_verification_command(cmd)


@pytest.mark.parametrize(
    "cmd",
    [
        "echo pytest",
        'cmd /c "echo pytest"',
        'cmd /c "echo foo ^& pytest"',
        "cmd /k pytest",
        "cmd /c",
        'cmd /c "pytest -q',
        "cmd /c mvn -DskipTests test",
        "mvn verify -Dmaven.test.skip=true",
        "mvn -f test compile",
        "mvn test-compile",
        "gradle build -x test",
        "cmd /c gradlew test --dry-run",
        "cmd /c pytest --collect-only",
        "cmd //c pytest --version",
        'cmd /c "echo foo || pytest"',
    ],
)
def test_windows_non_test_commands(cmd):
    assert not is_shell_verification_command(cmd)


@pytest.fixture
def soul():
    obj = object.__new__(KimiSoul)
    obj._working_state_store = WorkingStateStore()
    obj._current_turn_id = "current"
    obj._working_state_store.begin_turn(obj._current_turn_id)
    obj._current_turn_user_text = "Run the local tests"
    obj._token_ledger = TaskTokenLedger(None)
    obj._verification_gate = VerificationGate(max_nudges=0)
    obj._last_blocker_report = None
    return obj


def observe(soul, cmd, code, text="", *, is_error=False, **extras):
    args = {"command": cmd}
    if "match_expectation" in extras:
        args["match_expectation"] = extras["match_expectation"]
    call = ToolCall(
        id="c", function=ToolCall.FunctionBody(name="bash", arguments=orjson.dumps(args).decode())
    )
    result = SimpleNamespace(
        tool_call_id=call.id,
        return_value=SimpleNamespace(
            output=f"exit_code: {code}\noutput: |\n  {text}",
            message="",
            is_error=is_error,
            extras={"exit_code": code, **extras},
        ),
    )
    soul._observe_working_state([result], Message(role="assistant", content=[], tool_calls=[call]))


def outcome(soul, stop="no_tool_calls"):
    soul._record_task_outcome(criteria_summary={"stop_reason": stop})
    record = soul._token_ledger.outcomes()[-1]
    assert record["criteria_summary"]["stop_reason"] == stop
    assert record["outcome_version"] == 2
    return record


def test_unreadable_state_still_records_stop_without_success(soul):
    def unavailable():
        raise ValueError("unavailable")

    soul._working_state_store.snapshot = unavailable
    record = outcome(soul)
    assert record["verification_status"] == "insufficient_evidence"
    assert not record["verified_success"]


def test_configured_echo_cannot_verify():
    cmd = "cmd /c echo pytest"
    assert not is_shell_verification_command(cmd, configured_commands=[cmd])


def test_turn_verification_is_independent_of_stopping_and_previous_turns(soul):
    store = soul._working_state_store
    store.begin_turn("old")
    store.record_check("pytest", 0)
    store.begin_turn("current")
    observe(soul, "ls", 0)
    assert outcome(soul)["verification_status"] == "not_run"
    assert not outcome(soul)["verified_success"]
    observe(soul, "cmd //c python -m unittest test_demo", 0, "Ran 1 test in 0.01s\nOK")
    assert outcome(soul)["verification_status"] == "passed"
    assert outcome(soul)["verified_success"]
    assert not outcome(soul, "budget_exhausted")["verified_success"]
    store.record_edit("main.py")
    assert outcome(soul)["verification_status"] == "insufficient_evidence"
    observe(soul, "pytest tests/a.py", 1, "1 failed", is_error=True)
    assert outcome(soul)["verification_status"] == "failed"
    observe(soul, "pytest tests/b.py", 0, "1 passed")
    assert outcome(soul)["verification_status"] == "partial"
    assert not outcome(soul)["verified_success"]
    assert store.blockers[0]["classification"] == "failing_check"
    observe(soul, "pytest tests/a.py", 0, "1 passed")
    assert outcome(soul)["verified_success"]
    observe(soul, "sed -i 's/one/two/' main.py", 0)
    assert not outcome(soul)["verified_success"]


@pytest.mark.parametrize(
    ("cmd", "text"),
    [
        ("cmd /c python -m unittest discover", "Ran 0 tests in 0.00s\nOK"),
        ("cmd /c mvn test", "[INFO] Tests run: 0, Failures: 0, Errors: 0, Skipped: 0"),
        ("cmd /c mvn test", "[INFO] BUILD SUCCESS"),
        ("cmd /c mvn test", "[INFO] Tests run: 2, Failures: 0, Errors: 0, Skipped: 2"),
        ("cmd /c gradle test", "> Task :test NO-SOURCE"),
        ("ctest", "No test configuration file found!"),
        ("ctest", "No tests were found!!!"),
        ("ctest -N", "Total Tests: 3"),
        ("pytest -q", "no tests ran"),
        ("pytest -q", "2 skipped in 0.01s"),
    ],
)
def test_empty_run_does_not_verify_or_create_failing_blocker(soul, cmd, text):
    observe(soul, cmd, 0, text)
    assert outcome(soul)["verification_status"] == "insufficient_evidence"
    assert not soul._working_state_store.blockers
    assert not soul._working_state_store.facts_confirmed


def test_ctest_requires_a_passing_summary(soul):
    observe(soul, "ctest", 0, "50% tests passed, 1 tests failed out of 2")
    assert outcome(soul)["verification_status"] == "failed"
    observe(soul, "ctest", 0, "100% tests passed, 0 tests failed out of 2")
    assert outcome(soul)["verified_success"]


def test_maven_scope_and_count_preserved(soul):
    cmd = "cmd //c mvn.cmd -B test -pl widget -Dtest=WidgetTest"
    line = "[INFO] Tests run: 7, Failures: 0, Errors: 0, Skipped: 0"
    observe(soul, cmd, 0, f"{line} -- in WidgetTest\n{line}")
    [check] = outcome(soul)["criteria_summary"]["self_check"]["checks"]
    assert check["test_count"] == 7
    assert check["cmd"] == cmd
    assert check["ts"] > 0


@pytest.mark.parametrize(
    ("expect", "code", "passed"),
    [
        ("present", 0, True),
        ("present", 1, False),
        ("absent", 0, False),
        ("absent", 1, True),
        ("absent", 2, False),
    ],
)
def test_explicit_search_assertion(soul, expect, code, passed):
    observe(soul, "grep word file", code, is_error=not passed, match_expectation=expect)
    assert outcome(soul)["verified_success"] == passed
    [check] = soul._working_state_store.checks
    assert check["exit_code"] == code
    assert check["passed"] == passed
    assert bool(soul._working_state_store.blockers) != passed


def test_expected_search_is_not_a_verification(soul):
    store = soul._working_state_store
    observe(soul, "grep value f", 1, expected_exit_reason="no_match")
    observe(soul, "grep other f", 0)
    assert not store.checks and not store.blockers
    assert outcome(soul)["verification_status"] == "not_run"
    observe(soul, "grep [ f", 2, "invalid regex", is_error=True)
    assert store.tool_errors[-1]["exit_code"] == 2
    assert not store.checks and not store.blockers
    soul._configured_verification_commands = lambda: ["grep required f"]
    observe(soul, "grep required f", 1, expected_exit_reason="no_match")
    assert outcome(soul)["verification_status"] == "failed"
    assert store.blockers


def test_explicit_files_and_relevant_edits(soul):
    store = soul._working_state_store
    store.record_edit("alpha.py")
    store.record_edit("beta.py")
    observe(soul, "python -m py_compile unrelated.py", 0)
    assert outcome(soul)["verification_status"] == "partial"
    observe(soul, "python -m py_compile alpha.py", 0)
    assert store.changed_files["alpha.py"]["verification_status"] == "verified"
    assert store.changed_files["beta.py"]["verification_status"] == "untested"
    assert outcome(soul)["verification_status"] == "partial"
    observe(soul, "ruff check beta.py", 0)
    assert outcome(soul)["verified_success"]
    store.record_edit("beta.py")
    assert "STALE" in store.handoff_summary()
    assert outcome(soul)["verification_status"] == "partial"
    alpha = next(c for c in store.checks if c["covered_files"] == ["alpha.py"])
    assert not alpha["stale"]
    observe(soul, "ruff check beta.py", 0)
    assert outcome(soul)["verified_success"]


def test_unknown_or_masked_result_is_not_success(soul):
    observe(soul, "pytest || true", 0, "1 failed")
    observe(soul, "pytest", None, "command running in background")
    assert outcome(soul)["verification_status"] == "insufficient_evidence"
    observe(soul, "pytest", 1, "1 failed", is_error=True)
    observe(soul, "pytest", 0, "no tests ran")
    assert outcome(soul)["verification_status"] == "failed"


@pytest.mark.parametrize("cmd", [
    "pytest\ntrue", "pytest\r\necho finished", "pytest\n# done\ntrue",
    "pytest <<< input\ntrue",
])
def test_multiline_script_cannot_hide_a_failed_check(soul, cmd):
    observe(soul, cmd, 0, "finished")
    assert outcome(soul)["verification_status"] == "insufficient_evidence"


@pytest.mark.parametrize("cmd", [
    'PY=python\n"$PY" -m pytest\n', "pytest\n# finished", "pytest # example: foo | bar",
])
def test_setup_and_comments_do_not_mask_a_passing_check(soul, cmd):
    observe(soul, cmd, 0, "2 passed in 0.1s")
    assert outcome(soul)["verification_status"] == "passed"


@pytest.mark.parametrize(("cmd", "summary"), [
    ("pytest", "1 failed, 2 passed in 0.13s"),
    ("pytest", "== 2 passed, 1 error in 0.13s =="),
    ("python -m unittest", "Ran 3 tests in 0.1s\n\nFAILED (failures=1)"),
])
def test_failed_summary_overrides_wrapper_exit_zero(soul, cmd, summary):
    observe(soul, cmd, 0, summary)
    assert outcome(soul)["verification_status"] == "failed"


def test_outcome_counts_skip_legacy_success(tmp_path):
    path = tmp_path / "token_ledger.jsonl"
    ledger = TaskTokenLedger.restore(path)
    for status in (None, "not_run", "failed", "passed"):
        ledger.record_task_outcome(
            turn_id=str(status),
            verification_status=status,
            verified_success=True,
            criteria_summary={"stop_reason": "no_tool_calls"},
        )
    restored = TaskTokenLedger.restore(path)
    assert restored.outcome_counts() == {
        "turns": 4,
        "natural_stops": 4,
        "self_checks_passed": 1,
        "legacy": 1,
    }
    assert [r["verified_success"] for r in restored.outcomes()] == [True, False, False, True]


@pytest.mark.parametrize("key", ["patch", "input", "diff"])
def test_patch_edits_invalidate_only_the_target(soul, key):
    store = soul._working_state_store
    store.record_edit("keep.py")
    observe(soul, "ruff check keep.py", 0)
    diff = "--- a/changed.py\n+++ b/changed.py\n@@ -1 +1 @@\n-1\n+2\n"
    call = ToolCall(
        id="patch",
        function=ToolCall.FunctionBody(
            name="apply_patch", arguments=orjson.dumps({key: diff}).decode()
        ),
    )
    result = SimpleNamespace(tool_call_id=call.id, return_value=SimpleNamespace(is_error=False))
    soul._observe_working_state([result], Message(role="assistant", content=[], tool_calls=[call]))
    assert store.changed_files["keep.py"]["verification_status"] == "verified"
    assert store.changed_files["changed.py"]["verification_status"] == "untested"
    assert outcome(soul)["verification_status"] == "partial"
