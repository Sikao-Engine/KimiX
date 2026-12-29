"""Unit and live-execution tests for generic recursive cross-shell repair."""

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[3]
_BIN = str(_ROOT / "bin")
_SRC = str(_ROOT / "kimi-cli" / "src")
for _p in (_BIN, _SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kimi_cli.tools.file.bash import bash_tool, shell_common  # noqa: E402
from kimix_native.shell_compat import parser  # noqa: E402


def _sh_q(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def _fix(cmd: str) -> str:
    return shell_common.inspect_bash_command(cmd).command


def _run_bash(cmd: str, cwd: pathlib.Path) -> subprocess.CompletedProcess[str]:
    bash = bash_tool.find_bash()
    wrapped = bash_tool._with_msystem_neutralized(
        bash_tool._PIPEFAIL_PREFIX + cmd, bash
    )
    argv, env = bash_tool._bash_argv_env(wrapped)
    return subprocess.run(
        [bash, *argv],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        # Non-bash POSIX shells (zsh, ksh)
        (
            r"bash -c 'zsh -c '\''cmd.exe /c dir /b C:\dev\kimi-agent\ && echo OK'\'''",
            "bash -c 'zsh -c '\\''cmd.exe /c dir /b \"C:\\dev\\kimi-agent\" && echo OK'\\'''",
        ),
        (
            r"bash -c 'ksh -c '\''cmd.exe /c dir /b bin\ && echo OK'\'''",
            "bash -c 'ksh -c '\\''cmd.exe /c dir /b \"bin\" && echo OK'\\'''",
        ),
        (
            r"zsh -c 'cmd.exe //c dir /b bin\'",
            "zsh -c 'cmd.exe /c dir /b \"bin\"'",
        ),
        (
            r'''ksh -c 'cmd.exe /c "python -c \"import sys; print(sys.version_info[0])\""' ''',
            'ksh -c \'cmd.exe /c python -c "import sys; print(sys.version_info[0])"\' ',
        ),
        # PowerShell <-> Bash <-> cmd
        (
            r"""bash -c 'pwsh -NoProfile -Command "echo hi > nul; echo OK"'""",
            "bash -c 'pwsh -NoProfile -Command '\\''echo hi > $null; echo OK'\\'''",
        ),
        (
            r"pwsh -NoProfile -Command 'cmd.exe /c dir /b bin\'",
            "pwsh -NoProfile -Command 'cmd.exe /c dir /b \"bin\"'",
        ),
        (
            r"pwsh -NoProfile -Command 'cmd.exe /c dir /b C:\dev\kimi-agent\'",
            "pwsh -NoProfile -Command 'cmd.exe /c dir /b \"C:\\dev\\kimi-agent\"'",
        ),
        (
            r"bash -c 'pwsh -NoProfile -Command '\''cmd.exe /c dir /b C:\dev\kimi-agent\'\'''",
            "bash -c 'pwsh -NoProfile -Command '\\''cmd.exe /c dir /b \"C:\\dev\\kimi-agent\"'\\'''",
        ),
        (
            r"""pwsh -NoProfile -Command 'bash -c "cmd.exe /c dir /b bin\ && echo OK"'""",
            'pwsh -NoProfile -Command \'bash -c "cmd.exe /c dir /b `"bin`" && echo OK"\'',
        ),
        (
            r'cmd.exe /c pwsh -NoProfile -Command "echo hi > nul; echo OK"',
            "cmd.exe /c pwsh -NoProfile -Command 'echo hi > $null; echo OK'",
        ),
        (
            r"cmd.exe /c pwsh -NoProfile -Command 'cmd.exe /c dir /b bin\'",
            "cmd.exe /c pwsh -NoProfile -Command 'cmd.exe /c dir /b \"bin\"'",
        ),
        (
            r"cmd.exe /c powershell.exe -NoProfile -Command 'echo hi > nul; echo OK'",
            "cmd.exe /c powershell.exe -NoProfile -Command 'echo hi > $null; echo OK'",
        ),
        # cmd.exe in the middle of a chain
        (
            r'cmd.exe /c bash -c "cmd.exe /c dir /b bin\ && echo OK"',
            'cmd.exe /c bash -c "cmd.exe /c dir /b \\"bin\\" && echo OK"',
        ),
        (
            r"""bash -c 'cmd.exe /c bash -c "cmd.exe /c dir /b bin\ && echo OK"'""",
            'bash -c \'cmd.exe /c bash -c "cmd.exe /c dir /b \\"bin\\" && echo OK"\'',
        ),
        (
            r"cmd.exe /c cmd.exe /c dir /b bin" + "\\",
            'cmd.exe /c cmd.exe /c dir /b "bin"',
        ),
        (
            r'cmd.exe /c "bash -c \"cmd.exe /c dir /b bin\\\""',
            'cmd.exe /c bash -c "cmd.exe /c dir /b \\"bin\\""',
        ),
        # wsl.exe / busybox / find -exec wrappers
        (
            r"wsl.exe -d Ubuntu bash -c 'cmd.exe /c dir /b C:\dev\kimi-agent\ && echo OK'",
            "wsl.exe -d Ubuntu bash -c 'cmd.exe /c dir /b \"C:\\dev\\kimi-agent\" && echo OK'",
        ),
        (
            r"wsl.exe --exec sh -c 'cmd.exe /c dir /b bin\'",
            "wsl.exe --exec sh -c 'cmd.exe /c dir /b \"bin\"'",
        ),
        (
            r"bash -c 'wsl.exe bash -c '\''cmd.exe /c dir /b bin\'\'''",
            "bash -c 'wsl.exe bash -c '\\''cmd.exe /c dir /b \"bin\"'\\'''",
        ),
        (
            r"busybox sh -c 'cmd.exe /c dir /b bin\'",
            "busybox sh -c 'cmd.exe /c dir /b \"bin\"'",
        ),
        (
            r"find . -maxdepth 0 -exec sh -c 'cmd.exe /c dir /b bin\' \;",
            "find . -maxdepth 0 -exec sh -c 'cmd.exe /c dir /b \"bin\"' \\;",
        ),
        (
            r"bash -c 'find . -maxdepth 0 -exec sh -c '\''cmd.exe /c dir /b bin\'\'' \;'",
            "bash -c 'find . -maxdepth 0 -exec sh -c '\\''cmd.exe /c dir /b \"bin\"'\\'' \\;'",
        ),
    ],
)
def test_cross_shell_nested_repairs_are_idempotent(
    command: str, expected: str
) -> None:
    assert parser.parse(command).reconstruct() == command
    first = _fix(command)
    assert first == expected
    assert _fix(first) == first


@pytest.mark.parametrize(
    "command",
    [
        r'pwsh -NoProfile -EncodedCommand "ZQBjAGgAbwAgAGgAaQA="',
        r'pwsh -NoProfile -File "scripts/build.ps1"',
        "bash -s <<'EOF'\nzsh -c 'cmd.exe /c dir /b bin\\'\nEOF",
    ],
)
def test_refused_and_data_regions_pass_through_unchanged(command: str) -> None:
    assert _fix(command) == command


def test_deep_mixed_shell_nesting_and_depth_bound() -> None:
    from kimix_native.shell_compat.nested_shells import nested_shell_fix

    # 6-level mixed chain (previously blocked at _max_depth=4).
    mixed = "cmd.exe /c dir /b bin\\"
    for sh in ("ksh", "zsh", "ash", "dash", "sh", "bash"):
        mixed = f"{sh} -c {_sh_q(mixed)}"
    fixed = _fix(mixed)
    assert fixed != mixed
    assert _fix(fixed) == fixed
    assert '"bin"' in fixed

    # Explicit depth cap stops cleanly without raising or mutating beyond bound.
    assert nested_shell_fix(mixed, _max_depth=2) is None


@pytest.mark.skipif(sys.platform != "win32", reason="Windows shells only")
def test_cross_shell_nested_commands_run_live(tmp_path: pathlib.Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "ok.txt").write_text("hi", encoding="utf-8")

    # 6-level bash/sh chain
    chain = r"cmd.exe /c dir /b sub\ && echo OK"
    for sh in ("sh", "bash", "sh", "bash", "sh", "bash"):
        chain = f"{sh} -c {_sh_q(chain)}"

    live_cases = [
        chain,
        r"bash -c 'cmd.exe /c bash -c \"cmd.exe /c dir /b sub\ && echo OK\"'",
        r"cmd.exe /c bash -c \"cmd.exe /c dir /b sub\ && echo OK\"",
        r"pwsh -NoProfile -Command 'cmd.exe /c dir /b sub\'",
        r"cmd.exe /c pwsh -NoProfile -Command 'echo hi > nul; echo OK'",
        r"bash -c 'find . -maxdepth 0 -exec sh -c '\''cmd.exe /c dir /b sub\'\'' \;'",
    ]
    for raw in live_cases:
        cmd = raw.replace(r"\"", '"')
        fixed = _fix(cmd)
        res = _run_bash(fixed, tmp_path)
        assert res.returncode == 0, f"{cmd!r} -> {fixed!r}: {res.stderr}"
        assert "OK" in res.stdout or "ok.txt" in res.stdout
