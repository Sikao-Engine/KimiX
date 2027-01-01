"""Tests for kimi_cli.tools.file.bash.shell_common (shared one-shot shell helpers).

The bash tool, the pwsh tool and the todo tool all delegate their
one-shot command building here; these tests pin the shared behavior (fixer
pipeline order, argv/env shapes, PowerShell wrapper) so refactors of the
individual call sites cannot silently diverge.
"""
from __future__ import annotations

import sys
from typing import Any

import pytest

from kimi_cli.tools.file.bash import shell_common


def _is_powershell_name(path: str) -> bool:
    """True for ``powershell`` or any ``...powershell.exe`` path."""
    return path == "powershell" or path.lower().endswith("powershell.exe")


class TestPrepareBashCommand:
    def test_fixers_applied_in_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kimi_cli.tools.file.bash import bash_fix, bash_tool

        seen: list[str] = []
        orig_prepare = bash_tool._prepare_bash_cmd
        orig_fix = bash_fix.fix_bash_command

        def fake_prepare(cmd: str) -> str:
            seen.append("prepare")
            return orig_prepare(cmd)

        def fake_fix(cmd: str) -> Any:
            seen.append("fix")
            return orig_fix(cmd)

        monkeypatch.setattr(bash_tool, "_prepare_bash_cmd", fake_prepare)
        monkeypatch.setattr(bash_fix, "fix_bash_command", fake_fix)
        shell_common.prepare_bash_command("pwd")
        assert seen == ["prepare", "fix"]

    def test_plain_command_unchanged(self) -> None:
        assert shell_common.prepare_bash_command("echo hi") == "echo hi"

    def test_windows_backslash_path_converted(self) -> None:
        # Only *recognized* Windows path words are rewritten (see
        # ``TestUnquotedEscapeVsPathWord`` in ``tests/test_bash.py``): a
        # single-backslash relative word such as ``src\a.py`` is a POSIX escape
        # and must stay verbatim, while a multi-segment path word converts.
        result = shell_common.prepare_bash_command(r"cat src\sub\a.py")
        if sys.platform == "win32":
            assert "src/sub/a.py" in result
        else:
            assert result == r"cat src\sub\a.py"

    def test_windows_single_backslash_escape_preserved(self) -> None:
        # ``cat src\a.py`` asks bash for ``srca.py``; rewriting it would silently
        # address a different file.
        assert shell_common.prepare_bash_command(r"cat src\a.py") == r"cat src\a.py"

    def test_nul_redirect_rewritten(self) -> None:
        result = shell_common.prepare_bash_command("echo hi > nul")
        if sys.platform == "win32":
            assert result == "echo hi > /dev/null"
        else:
            assert result == "echo hi > nul"

    def test_heredoc_body_passes_the_whole_pipeline_unchanged(self) -> None:
        r"""Heredoc bodies are data: neither fixer stage may touch them.

        The body carries ``\\r\\n`` (a backslash *pair*: the historical bug
        turned it into ``//r//n``), a ``nul``-looking word and a ``/tmp``-style
        path, i.e. the two spellings ``fix_bash_command`` rewrites elsewhere.
        Both fixer stages must leave the body byte-for-byte while still
        normalizing the command that follows it.
        """
        body = "nl = '\\r\\n'\n" + "nul > nul\n" + "tmp=/tmp/x\n"
        cmd = "python - <<'EOF'\n" + body + "EOF\ncat src\\sub\\a.py\n"
        fixed_tail = (
            "cat src/sub/a.py\n" if sys.platform == "win32" else "cat src\\sub\\a.py\n"
        )
        assert shell_common.prepare_bash_command(cmd) == (
            "python - <<'EOF'\n" + body + "EOF\n" + fixed_tail
        )


class TestBashArgv:
    def test_login_argv_and_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
        argv, env = shell_common.bash_argv("echo hi", login=True)
        assert argv == ["/bin/bash", "-l", "-c", "echo hi"]
        assert isinstance(env, dict)

    def test_non_login_argv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
        argv, _env = shell_common.bash_argv("echo hi", login=False)
        assert argv == ["/bin/bash", "-c", "echo hi"]

    def test_default_is_non_login(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
        argv, _env = shell_common.bash_argv("echo hi")
        assert argv == ["/bin/bash", "-c", "echo hi"]

    def test_login_argv_preserves_path_on_git_bash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: r"C:\Git\bin\bash.exe")
        monkeypatch.setattr(bash_tool, "_is_git_bash_install", lambda _p: True)
        monkeypatch.setattr(bash_tool.sys, "platform", "win32")
        monkeypatch.setenv("PATH", r"C:\be\venv\Scripts;C:\Windows")
        argv, env = shell_common.bash_argv("echo hi", login=True)
        assert argv[0] == r"C:\Git\bin\bash.exe"
        assert argv[1] == "-l"
        assert env.get("MSYS2_PATH_TYPE") == "inherit"
        assert env.get("KIMIX_INHERITED_PATH", "").endswith(
            r"C:\be\venv\Scripts;C:\Windows"
        )
        assert "cygpath -up" in argv[3]

    def test_fallback_to_bash_name(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: None)
        argv, env = shell_common.bash_argv("echo hi")
        assert argv[0] == "bash"
        assert isinstance(env, dict)


class TestBashFileArgv:
    def test_argv_and_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
        argv, env = shell_common.bash_file_argv("/tmp/run.sh")
        assert argv == ["/bin/bash", "/tmp/run.sh"]
        assert isinstance(env, dict)

    def test_login_argv_opt_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import bash_tool

        monkeypatch.setattr(bash_tool, "find_bash", lambda: "/bin/bash")
        argv, _env = shell_common.bash_file_argv("/tmp/run.sh", login=True)
        assert argv == ["/bin/bash", "-l", "/tmp/run.sh"]


class TestWrapPwshCommand:
    def test_wrapper_contents(self) -> None:
        wrapped = shell_common.wrap_pwsh_command("Get-Location")
        assert wrapped.startswith(shell_common.PWSH_WRAP_PRE)
        # WRAP_KX must not override [Console]::OutputEncoding (CP936 safety).
        assert "[Console]::OutputEncoding" not in wrapped
        assert "$OutputEncoding=[System.Text.UTF8Encoding]::new($false);" in wrapped
        assert (
            "try{Get-Location}catch{[Console]::Error.WriteLine($_.Exception.Message);exit 1};"
            in wrapped
        )
        assert wrapped.endswith(
            "if(-not $?){if($LASTEXITCODE){exit $LASTEXITCODE};exit 1};exit 0"
        )


class TestPwshArgv:
    def test_pwsh7_argv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: r"C:\pwsh.exe")
        argv, hint = shell_common.pwsh_argv("Write-Output hi")  # type: ignore[misc]
        assert argv[0] == r"C:\pwsh.exe"
        assert argv[1:7] == ["-NoP", "-NonI", "-Exec", "Bypass", "-NoL", "-Command"]
        assert "try{Write-Output hi}catch" in argv[7]
        assert hint == r"PowerShell executable not found: C:\pwsh.exe"

    def test_invalid_command_returns_none(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kimi_cli.tools.file.bash import pwsh_fix

        monkeypatch.setattr(pwsh_fix, "fix_pwsh_command", lambda cmd: None)
        assert shell_common.pwsh_argv("whatever") is None

    def test_ps51_fallback_transform(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kimi_cli.tools.file.bash import process_pwsh, pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
        monkeypatch.setattr(
            process_pwsh, "pwsh_transform", lambda cmd: ("transformed", ["warn"])
        )
        argv, hint = shell_common.pwsh_argv("Write-Output hi")  # type: ignore[misc]
        assert "transformed" in argv[7]
        assert _is_powershell_name(argv[0])
        assert hint == f"PowerShell executable not found: {argv[0]}"

    def test_nul_redirect_rewritten(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: r"C:\pwsh.exe")
        argv, _hint = shell_common.pwsh_argv("Write-Output hi > nul")  # type: ignore[misc]
        assert argv is not None
        assert "try{Write-Output hi > $null}" in argv[7]


class TestPwshFileArgv:
    def test_pwsh7_file_argv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: r"C:\pwsh.exe")
        argv, hint = shell_common.pwsh_file_argv(r"C:\scripts\run.ps1")
        assert argv == [
            r"C:\pwsh.exe",
            "-NoP", "-NonI", "-Exec", "Bypass", "-NoL", "-File",
            r"C:\scripts\run.ps1",
        ]
        assert hint == r"PowerShell executable not found: C:\pwsh.exe"

    def test_fallback_file_argv(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
        argv, _hint = shell_common.pwsh_file_argv("run.ps1")
        assert _is_powershell_name(argv[0])
        assert argv[1:7] == ["-NoP", "-NonI", "-Exec", "Bypass", "-NoL", "-File"]
        assert argv[7] == "run.ps1"


class TestPwshExecutable:
    def test_returns_pwsh7(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: r"C:\pwsh.exe")
        assert shell_common.pwsh_executable() == r"C:\pwsh.exe"

    def test_returns_ps51_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from kimi_cli.tools.file.bash import pwsh_tool

        monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: None)
        exe = shell_common.pwsh_executable()
        assert _is_powershell_name(exe)
