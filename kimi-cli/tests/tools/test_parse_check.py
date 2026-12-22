"""Tests for parse_check syntax helpers."""

from __future__ import annotations

import warnings
from unittest.mock import patch

import pytest

from kimi_cli.tools.file.parse_check import introduced_parse_failure, source_parses


@pytest.mark.parametrize(
    "text, path, expected",
    [
        ("x = 1\n", "foo.py", True),
        ("x =\n", "foo.py", False),
        ("{\"a\": 1}", "foo.json", True),
        ("{\"a\": broken}", "foo.json", False),
        ("a: 1\n", "foo.yaml", True),
        ("a: [", "foo.yaml", False),
        ("[table]\nkey = 1\n", "foo.toml", True),
        ("[table\nkey = 1\n", "foo.toml", False),
        ("<root></root>", "foo.xml", True),
        ("<root><broken</root>", "foo.xml", False),
        ("anything", "foo.txt", True),
        ("", "foo.md", True),
    ],
)
def test_source_parses(text: str, path: str, expected: bool) -> None:
    assert source_parses(text, path) is expected


def test_source_parses_python_no_syntax_warning_for_invalid_escapes() -> None:
    r"""Invalid escape sequences ("\g", "\l", "\p") must not leak SyntaxWarning.

    The parse guard runs in the background of edit/write tool calls; warnings
    about the checked file's content would otherwise pollute the tool output.
    """
    text = 'path = "C:\\path\\file"\nname = "\\group\\label"\n'
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        assert source_parses(text, "foo.py") is True


@pytest.mark.parametrize(
    "prev, next, path, expected",
    [
        ("x = 1\n", "x = 2\n", "foo.py", False),
        ("x = 1\n", "x =\n", "foo.py", True),
        ("x =\n", "x = 1\n", "foo.py", False),
        ("x =\n", "x =\n", "foo.py", False),
    ],
)
def test_introduced_parse_failure(prev: str, next: str, path: str, expected: bool) -> None:
    assert introduced_parse_failure(prev, next, path) is expected


def test_introduced_parse_failure_short_circuits_next_first() -> None:
    """When `next` parses, `prev` should not be re-parsed."""
    with patch("kimi_cli.tools.file.parse_check.source_parses") as mock:
        mock.return_value = True
        assert introduced_parse_failure("x = 1\n", "x = 2\n", "foo.py") is False
        # Should be called once with next, never with prev.
        mock.assert_called_once_with("x = 2\n", "foo.py")


# ---------------------------------------------------------------------------
# TypeScript / TSX parse checking (D12.4)
# ---------------------------------------------------------------------------


def _force_ts_heuristic(monkeypatch: pytest.MonkeyPatch) -> None:
    import kimi_cli.tools.file.parse_check as parse_check_mod

    monkeypatch.setattr(parse_check_mod, "_probe_ts_toolchain", lambda file_path: None)


@pytest.mark.parametrize(
    "text, path, expected",
    [
        ("const x: number = 1;\nexport {};\n", "a.ts", True),
        ("const s = 'foo'; const t = `a${1 + 2}b`;", "a.ts", True),
        ("const re = /[()'\"]/; const x = 1;", "a.ts", True),
        ("if (ok) /re/.test(x);", "a.ts", True),
        ("function broken( {", "a.ts", False),
        ("const x = (1 + ;", "a.ts", False),
        ("function f() { const x = [1, 2; }", "a.ts", False),
        ("const x = <div>don't (smile</div>;", "a.tsx", True),
        (
            "const x = <div><span>{items.map(i => <li key={i}>{i}</li>)}</span></div>;",
            "a.tsx",
            True,
        ),
        ('const x = <div className="a">ok</div>;', "a.tsx", True),
        ("export const f = <T,>(x: T) => x;", "a.tsx", True),
        ("function broken( {\n  const el = <div>ok</div>;\n", "a.tsx", False),
    ],
)
def test_ts_balance_heuristic_zero_false_positives(
    text: str, path: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The built-in fallback accepts tricky valid TS/TSX and rejects bracket errors."""
    import kimi_cli.tools.file.parse_check as parse_check_mod

    _force_ts_heuristic(monkeypatch)
    assert parse_check_mod._ts_balance_heuristic(
        text, is_tsx=path.endswith(".tsx")
    ) is expected
    assert source_parses(text, path) is expected


def test_source_parses_typescript_uses_heuristic_when_no_toolchain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_ts_heuristic(monkeypatch)
    assert source_parses("const x: number = 1;\n", "foo.ts") is True
    assert source_parses("function f( {\n", "foo.ts") is False
    assert source_parses("const el = <div>ok</div>;\n", "foo.tsx") is True
    assert introduced_parse_failure(
        "const x: number = 1;\n", "function f( {\n", "foo.ts"
    ) is True


def test_ts_toolchain_probe_is_cached_once_per_process(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import kimi_cli.tools.file.parse_check as parse_check_mod

    calls: list[object] = []
    monkeypatch.setattr(parse_check_mod, "_ts_toolchain_probed", False)
    monkeypatch.setattr(parse_check_mod, "_ts_toolchain", None)
    monkeypatch.setattr(
        parse_check_mod,
        "_detect_ts_toolchain",
        lambda file_path: calls.append(file_path) or ("typescript", "node"),
    )

    assert parse_check_mod._probe_ts_toolchain(tmp_path / "a.ts") == (
        "typescript",
        "node",
    )
    assert parse_check_mod._probe_ts_toolchain(tmp_path / "b.ts") == (
        "typescript",
        "node",
    )
    assert len(calls) == 1


def test_check_typescript_package_return_code_semantics(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """rc 0 = parses, rc 1 = parse failure, rc 2 / errors = cannot prove failure."""
    from types import SimpleNamespace

    import kimi_cli.tools.file.parse_check as parse_check_mod

    target = tmp_path / "a.ts"
    monkeypatch.setattr(
        parse_check_mod,
        "_run_probe",
        lambda argv, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    assert parse_check_mod._check_typescript_package("node", "ok", target) is True
    monkeypatch.setattr(
        parse_check_mod,
        "_run_probe",
        lambda argv, **kw: SimpleNamespace(returncode=1, stdout="", stderr="TS1005"),
    )
    assert parse_check_mod._check_typescript_package("node", "bad", target) is False
    monkeypatch.setattr(
        parse_check_mod,
        "_run_probe",
        lambda argv, **kw: SimpleNamespace(returncode=2, stdout="", stderr=""),
    )
    assert parse_check_mod._check_typescript_package("node", "ok", target) is True
    monkeypatch.setattr(parse_check_mod, "_run_probe", lambda argv, **kw: None)
    assert parse_check_mod._check_typescript_package("node", "ok", target) is True


def test_check_tsc_ignores_type_errors_and_rejects_syntax_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from types import SimpleNamespace

    import kimi_cli.tools.file.parse_check as parse_check_mod

    target = tmp_path / "a.ts"
    monkeypatch.setattr(
        parse_check_mod,
        "_run_probe",
        lambda argv, **kw: SimpleNamespace(
            returncode=1,
            stdout="a.ts(1,1): error TS2304: Cannot find name 'foo'.",
            stderr="",
        ),
    )
    assert parse_check_mod._check_tsc("tsc", "const x = foo;", target) is True

    monkeypatch.setattr(
        parse_check_mod,
        "_run_probe",
        lambda argv, **kw: SimpleNamespace(
            returncode=1,
            stdout="a.ts(1,1): error TS1005: ';' expected.",
            stderr="",
        ),
    )
    assert parse_check_mod._check_tsc("tsc", "const x = ;", target) is False
