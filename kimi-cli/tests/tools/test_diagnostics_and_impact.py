"""Phase 4 Part A tests: diagnostics, cmd_diff, env_recon, test_impact."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from kimi_cli.repo import env_recon as env_recon_mod
from kimi_cli.repo.env_recon import (
    discover_env_recon,
    env_recon_cache_path,
    get_env_recon,
    load_cached_env_recon,
    load_env_recon,
)
from kimi_cli.repo.test_impact import (
    aselect_impacted_tests,
    render_impact_hint,
    select_impacted_tests,
)
from kimi_cli.tools.file import cmd_diff
from kimi_cli.tools.file.diagnostics import (
    StructuredDiagnostic,
    extract_diagnostics,
    render_diagnostics_summary,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1. diagnostics.py — exact StructuredDiagnostic records
# ═══════════════════════════════════════════════════════════════════════════


def test_diagnostics_parses_pytest_summary_with_block_location() -> None:
    text = """\
============================= test session starts ==============================
________________________________ test_add _________________________________
tests/test_math.py:12: in test_add
    assert add(1, 1) == 3
E   AssertionError: assert 2 == 3
=========================== short test summary info ============================
FAILED tests/test_math.py::test_add - AssertionError: assert 2 == 3
1 failed in 0.05s
"""
    diags = extract_diagnostics(text)
    assert diags == [
        StructuredDiagnostic(
            path="tests/test_math.py",
            line=12,
            col=0,
            severity="error",
            code="pytest",
            message="AssertionError: assert 2 == 3",
            test_name="tests/test_math.py::test_add",
        )
    ]


def test_diagnostics_parses_mypy_output() -> None:
    text = """\
pkg/app.py:12: error: Incompatible return value type (got "str", expected "int")  [return-value]
pkg/util.py:5:3: warning: Unused "type: ignore" comment  [unused-ignore]
Found 2 errors in 2 files (checked 3 source files)
"""
    diags = extract_diagnostics(text)
    assert diags == [
        StructuredDiagnostic(
            path="pkg/app.py",
            line=12,
            col=0,
            severity="error",
            code="return-value",
            message='Incompatible return value type (got "str", expected "int")',
        ),
        StructuredDiagnostic(
            path="pkg/util.py",
            line=5,
            col=3,
            severity="warning",
            code="unused-ignore",
            message='Unused "type: ignore" comment',
        ),
    ]


def test_diagnostics_parses_ruff_output() -> None:
    text = """\
pkg/app.py:3:8: F401 [*] `os` imported but unused
pkg/app.py:10:1: E501 Line too long (100 > 88)
"""
    diags = extract_diagnostics(text)
    assert diags == [
        StructuredDiagnostic(
            path="pkg/app.py",
            line=3,
            col=8,
            severity="error",
            code="F401",
            message="`os` imported but unused",
        ),
        StructuredDiagnostic(
            path="pkg/app.py",
            line=10,
            col=1,
            severity="error",
            code="E501",
            message="Line too long (100 > 88)",
        ),
    ]


def test_diagnostics_parses_tsc_output() -> None:
    text = """\
src/app.ts(12,5): error TS2322: Type 'string' is not assignable to type 'number'.
src/util.ts(3,1): warning TS6133: 'x' is declared but its value is never read.
"""
    diags = extract_diagnostics(text)
    assert diags == [
        StructuredDiagnostic(
            path="src/app.ts",
            line=12,
            col=5,
            severity="error",
            code="TS2322",
            message="Type 'string' is not assignable to type 'number'.",
        ),
        StructuredDiagnostic(
            path="src/util.ts",
            line=3,
            col=1,
            severity="warning",
            code="TS6133",
            message="'x' is declared but its value is never read.",
        ),
    ]


def test_diagnostics_parses_python_traceback_innermost_frame() -> None:
    text = """\
Traceback (most recent call last):
  File "app/main.py", line 10, in main
    run()
  File "app/main.py", line 42, in run
    x = 1 / 0
ZeroDivisionError: division by zero
"""
    diags = extract_diagnostics(text)
    assert diags == [
        StructuredDiagnostic(
            path="app/main.py",
            line=42,
            col=0,
            severity="error",
            code="ZeroDivisionError",
            message="division by zero",
            test_name=None,
        )
    ]


def test_diagnostics_parses_gcc_and_pyright_and_rustc() -> None:
    gcc = "src/main.c:7:5: warning: unused variable 'x' [-Wunused-variable]\n"
    gcc_diags = extract_diagnostics(gcc)
    assert len(gcc_diags) == 1
    assert gcc_diags[0].path == "src/main.c"
    assert gcc_diags[0].line == 7
    assert gcc_diags[0].col == 5
    assert gcc_diags[0].severity == "warning"
    assert gcc_diags[0].code == "Wunused-variable"
    assert gcc_diags[0].message == "unused variable 'x'"

    pyright = (
        '  /repo/pkg/app.py:9:4 - error: Cannot access member "x" '
        'for type "Y" (reportAttributeAccessIssue)\n'
    )
    pr_diags = extract_diagnostics(pyright)
    assert len(pr_diags) == 1
    assert pr_diags[0].path == "/repo/pkg/app.py"
    assert pr_diags[0].line == 9
    assert pr_diags[0].col == 4
    assert pr_diags[0].code == "reportAttributeAccessIssue"

    rust = (
        "error[E0308]: mismatched types\n"
        " --> src/main.rs:12:9\n"
        "  |\n"
    )
    rust_diags = extract_diagnostics(rust)
    assert len(rust_diags) == 1
    assert rust_diags[0].path == "src/main.rs"
    assert rust_diags[0].line == 12
    assert rust_diags[0].col == 9
    assert rust_diags[0].code == "E0308"
    assert rust_diags[0].message == "mismatched types"


def test_render_diagnostics_summary_preserves_exact_locations() -> None:
    diags = [
        StructuredDiagnostic(path="pkg/app.py", line=12, col=0, code="mypy", message="bad"),
        StructuredDiagnostic(path="pkg/app.py", line=3, col=8, code="F401", message="unused"),
    ]
    rendered = render_diagnostics_summary(diags)
    assert "pkg/app.py:12" in rendered
    assert "pkg/app.py:3:8" in rendered
    assert rendered.startswith("Diagnostics (2):")


# ═══════════════════════════════════════════════════════════════════════════
# 2. cmd_diff — fixed / still failing / new delta on second run
# ═══════════════════════════════════════════════════════════════════════════


def test_cmd_diff_reports_fixed_remaining_new_on_second_run() -> None:
    cmd_diff.reset_cmd_diff_state()
    command = "pytest tests/test_cmd_diff_fixture.py"
    try:
        out1 = (
            "FAILED tests/test_cmd_diff_fixture.py::test_one - AssertionError: one\n"
            "FAILED tests/test_cmd_diff_fixture.py::test_two - AssertionError: two\n"
        )
        assert cmd_diff.record_and_diff(command, out1, 1) is None

        out2 = (
            "FAILED tests/test_cmd_diff_fixture.py::test_two - AssertionError: two\n"
            "FAILED tests/test_cmd_diff_fixture.py::test_three - AssertionError: three\n"
        )
        delta = cmd_diff.record_and_diff(command, out2, 1)
        assert delta is not None
        assert "[Delta vs previous run: 1 fixed, 1 still failing, 1 new failures]" in delta
        assert "Still failing (1):" in delta
        assert "test_two" in delta
        assert "New failures (1):" in delta
        assert "test_three" in delta
        assert "Fixed (1):" in delta
        assert "test_one" in delta

        # Third run passes: both outstanding failures become fixed.
        passed = cmd_diff.record_and_diff(command, "1 passed in 0.01s\n", 0)
        assert passed is not None
        assert "[Delta vs previous run: 2 fixed, 0 still failing, 0 new failures]" in passed
    finally:
        cmd_diff.reset_cmd_diff_state()


def test_cmd_diff_ignores_non_verification_commands_and_first_pass() -> None:
    cmd_diff.reset_cmd_diff_state()
    try:
        assert cmd_diff.is_verification_command("ls -la") is False
        assert cmd_diff.is_verification_command("pytest -q") is True
        assert cmd_diff.record_and_diff("echo hello", "hello", 0) is None
        # First passing verification run records but returns no delta.
        assert cmd_diff.record_and_diff("pytest -q tests/x.py", "1 passed", 0) is None
        # Re-running a passing command with identical output yields no noise.
        assert cmd_diff.record_and_diff("pytest -q tests/x.py", "1 passed", 0) is None
    finally:
        cmd_diff.reset_cmd_diff_state()


async def test_attach_output_footer_appends_diagnostics_and_delta() -> None:
    cmd_diff.reset_cmd_diff_state()
    command = "mypy tests/attach_footer_fixture.py"
    output = 'pkg/attach.py:12: error: bad type  [arg-type]\n'
    try:
        first = await cmd_diff.attach_output_footer(command, output, 1, "NORMAL OUTPUT")
        assert first.startswith("NORMAL OUTPUT")
        assert "Diagnostics (1):" in first
        assert "pkg/attach.py:12" in first

        second = await cmd_diff.attach_output_footer(command, output, 1, "NORMAL OUTPUT 2")
        assert "NORMAL OUTPUT 2" in second
        assert (
            "[Delta vs previous run: 0 fixed, 1 still failing, 0 new failures]"
            in second
        )
        assert "pkg/attach.py:12" in second
    finally:
        cmd_diff.reset_cmd_diff_state()


# ═══════════════════════════════════════════════════════════════════════════
# 3. test_impact — impact-based test selection on a multi-module fixture
# ═══════════════════════════════════════════════════════════════════════════


def _write_repo(root: Path) -> None:
    (root / ".kimix").mkdir(parents=True, exist_ok=True)
    (root / ".kimix" / "config.json").write_text(
        '{"test_commands": ["uv run pytest -q"]}', encoding="utf-8"
    )
    (root / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(parents=True, exist_ok=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (root / "pkg" / "helper.py").write_text(
        "def helper_value():\n    return 2\n", encoding="utf-8"
    )
    (root / "pkg" / "service.py").write_text(
        "from pkg.helper import helper_value\n\n\ndef service():\n    return helper_value()\n",
        encoding="utf-8",
    )
    (root / "pkg" / "unrelated.py").write_text(
        "def unrelated_value():\n    return 3\n", encoding="utf-8"
    )
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "test_a.py").write_text(
        "from pkg.a import alpha\n\n\ndef test_alpha():\n    assert alpha() == 1\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_service.py").write_text(
        "from pkg.service import service\n\n\ndef test_service():\n    assert service() == 2\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_unrelated.py").write_text(
        "from pkg.unrelated import unrelated_value\n\n\ndef test_unrelated():\n"
        "    assert unrelated_value() == 3\n",
        encoding="utf-8",
    )


def test_test_impact_selects_only_matching_and_importing_tests(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)

    # Direct module: foo -> test_foo.py only (unrelated tests excluded).
    direct = select_impacted_tests(root, ["pkg/a.py"])
    assert "tests/test_a.py" in direct.test_files
    assert "tests/test_unrelated.py" not in direct.test_files
    assert "tests/test_service.py" not in direct.test_files
    assert direct.fallback is False
    assert direct.test_reasons["tests/test_a.py"].startswith("direct match")
    # Suggested command uses the configured pytest base + test file.
    assert direct.suggested_commands == ["uv run pytest -q tests/test_a.py"]
    assert "tests/test_a.py" in render_impact_hint(direct)

    # No direct name match for helper.py, but tests/test_service.py imports
    # pkg.service -> pkg.helper (reverse-import closure).
    closure = select_impacted_tests(root, ["pkg/helper.py"])
    assert "tests/test_service.py" in closure.test_files
    assert "tests/test_a.py" not in closure.test_files
    assert "tests/test_unrelated.py" not in closure.test_files
    assert closure.fallback is False

    # No test mapping at all -> fallback to the configured fast smoke command.
    fallback = select_impacted_tests(root, ["README.md"])
    assert fallback.fallback is True
    assert fallback.test_files == []
    assert fallback.fallback_command == "uv run pytest -q"
    assert fallback.suggested_commands == ["uv run pytest -q"]


async def test_test_impact_async_wrapper(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_repo(root)
    result = await aselect_impacted_tests(root, ["pkg/a.py"])
    assert result.test_files == ["tests/test_a.py"]


# ═══════════════════════════════════════════════════════════════════════════
# 4. env_recon — command discovery + manifest cache invalidation
# ═══════════════════════════════════════════════════════════════════════════


def test_env_recon_discovers_commands_and_explicit_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (root / "package.json").write_text(
        '{"name": "demo", "scripts": {"test": "vitest run"}, '
        '"devDependencies": {"vitest": "1.0.0", "typescript": "5.0.0"}}',
        encoding="utf-8",
    )
    (root / ".kimix").mkdir()
    (root / ".kimix" / "config.json").write_text(
        '{"test_commands": ["custom test cmd"], '
        '"format_commands": {".py": "ruff format {file}"}}',
        encoding="utf-8",
    )

    def fake_which(name: str, work_dir: Path | None = None) -> str | None:
        table = {
            "uv": "/fake/uv",
            "pytest": "/fake/pytest",
            "npm": "/fake/npm",
            "ruff": "/fake/ruff",
            "eslint": "/fake/eslint",
            "mypy": "/fake/mypy",
            "pyright": "/fake/pyright",
            "tsc": "/fake/tsc",
            "cargo": "/fake/cargo",
            "go": "/fake/go",
            "xmake": "/fake/xmake",
        }
        return table.get(name)

    monkeypatch.setattr(env_recon_mod, "_which", fake_which)
    monkeypatch.setattr(env_recon_mod, "_probe_version", lambda *a, **k: "1.2.3")

    recon = discover_env_recon(root, probe_versions=True)
    # Explicit test command first, then discovered runners in order.
    assert recon.test_commands[0] == "custom test cmd"
    assert "uv run pytest" in recon.test_commands
    assert "pytest" in recon.test_commands
    assert "npm test" in recon.test_commands
    assert "vitest run" in recon.test_commands
    # Explicit format_commands override discovery.
    assert recon.format_commands[".py"] == "ruff format {file}"
    # Lint/typecheck discovery.
    assert "ruff check ." in recon.lint_commands
    assert "eslint ." in recon.lint_commands
    assert "mypy ." in recon.typecheck_commands
    assert "pyright" in recon.typecheck_commands
    assert "tsc --noEmit" in recon.typecheck_commands
    assert "python" in recon.languages
    assert "javascript" in recon.languages
    assert recon.runtimes["python"] == "1.2.3"
    assert recon.baseline_status == "unknown"


def test_env_recon_discovers_format_commands_without_explicit_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nname="demo"\n', encoding="utf-8")

    def fake_which(name: str, work_dir: Path | None = None) -> str | None:
        return {"ruff": "/fake/ruff", "uv": "/fake/uv"}.get(name)

    monkeypatch.setattr(env_recon_mod, "_which", fake_which)
    recon = discover_env_recon(root, probe_versions=False)
    assert recon.format_commands[".py"] == "ruff format {file}"
    assert recon.test_commands == ["uv run pytest"]


async def test_env_recon_cache_invalidates_on_manifest_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    manifest = root / "pyproject.toml"
    manifest.write_text('[project]\nname="demo"\n', encoding="utf-8")

    def fake_which(name: str, work_dir: Path | None = None) -> str | None:
        return {"uv": "/fake/uv", "pytest": "/fake/pytest"}.get(name)

    monkeypatch.setattr(env_recon_mod, "_which", fake_which)
    monkeypatch.setattr(env_recon_mod, "_probe_version", lambda *a, **k: "v1")

    first = await get_env_recon(root, probe_versions=True)
    cache_path = env_recon_cache_path(root)
    assert cache_path.is_file()
    assert load_cached_env_recon(root) is not None

    # Unchanged manifest -> cached object returned (no rediscovery).
    again = await get_env_recon(root, probe_versions=True)
    assert again.generated_at == first.generated_at
    assert again.runtimes == first.runtimes

    # Change a key manifest file -> cached entry is stale.
    manifest.write_text('[project]\nname="demo"\nversion = "9.9.9"\n', encoding="utf-8")
    assert load_cached_env_recon(root) is None
    refreshed = await get_env_recon(root, probe_versions=True)
    assert refreshed.manifest_fingerprint != first.manifest_fingerprint
    assert load_cached_env_recon(root) is not None

    # Sync load API also works off the fresh cache.
    sync_loaded = load_env_recon(root, probe_versions=False)
    assert sync_loaded.test_commands == refreshed.test_commands


def test_env_recon_handles_cmd_executables_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    from kimi_cli.repo import env_recon

    if env_recon.sys.platform != "win32":
        pytest.skip("Windows-only .cmd argv wrapping")
    argv = env_recon.build_exec_argv(r"C:\tools\npm.cmd", ["--version"])
    assert argv[0].lower().endswith(("cmd.exe", "cmd"))
    assert argv[-2].lower().endswith("npm.cmd")
    assert argv[-1] == "--version"
    plain = env_recon.build_exec_argv(r"C:\tools\ruff.exe", ["format"])
    assert plain == [r"C:\tools\ruff.exe", "format"]
