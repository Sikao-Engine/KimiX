"""Tests for Windows shell reliability fixes (hardline newlines and power-command
positions, MSYS path-conversion policy, workdir/cwd, ignored max_output_tokens,
exit-129 hints, failure hints and the bash silent no-op edit warning)."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from kimi_cli.session import Session
from kimi_cli.tools.file.bash.bash_tool import (
    Bash,
    BashParams,
    _bash_argv_env,
    _bash_subprocess_env,
    _msys_path_conversion_disabled,
    find_bash,
)
from kimi_cli.tools.file.bash.bash_fix import msys_path_conversion_disabled
from kimi_cli.tools.file.bash.output_enhance import shell_exit_hint
from kimi_cli.tools.file.bash.preflight import suggest_failure_hint
from kimi_cli.tools.file.bash.safety import check_hardline_blocked
from kimi_cli.tools.file.bash.workspace_change import (
    EDIT_NOOP_WARNING,
    diff_workspace_snapshots,
    is_edit_like_command,
    should_skip_noop_warning,
    snapshot_workspace,
    workspace_change_note,
)
from kosong.tooling import ToolError, ToolOk

BASH_PATH = find_bash()
BASH_AVAILABLE = BASH_PATH is not None


def _session(work_dir: Path | None = None) -> MagicMock:
    session = MagicMock(spec=Session)
    session.custom_data = {}
    session.custom_config.get.return_value = {}
    if work_dir is not None:
        session.work_dir = work_dir
    return session


def _make_bash(session: MagicMock) -> Bash:
    with patch(
        "kimi_cli.tools.file.bash.bash_tool._should_enable_bash", return_value=True
    ), patch("kimi_cli.tools.file.bash.bash_tool.find_bash", return_value="bash"):
        return Bash(session=session)


def _configure_process_task(mock_pt: Any) -> MagicMock:
    """Configure a mocked ProcessTask for one complete one-shot/interactive run."""
    mock_instance = MagicMock()

    def future(value: Any) -> asyncio.Future:
        result: asyncio.Future = asyncio.Future()
        result.set_result(value)
        return result

    mock_instance.start = MagicMock(return_value=future("bash-test-id"))
    mock_instance.wait = MagicMock(return_value=future(None))
    mock_instance.wait_with_monitor = MagicMock(
        return_value=future((False, 0.0, False))
    )
    mock_instance.thread_is_alive = MagicMock(return_value=future(False))
    mock_instance.stop = AsyncMock()
    mock_instance.stream = MagicMock()
    mock_instance.stream.pop_output = MagicMock(return_value=future("mock output"))
    mock_instance.stream.success = MagicMock(return_value=future(True))
    mock_instance.stream.exit_code = 0
    mock_instance.stream.process_elapsed = None
    mock_pt.return_value = mock_instance
    return mock_instance


# ── Hardline safety: newline is a real command separator ──────────────────────


class TestHardlineNewlines:
    def test_multiline_variable_delete_is_not_blocked(self) -> None:
        """Tokens on later lines must not leak into an earlier rm target list."""
        script = (
            'base="build tmp"\n'
            'rm -rf "$base"\n'
            'mkdir -p "$base"\n'
            'python - "$base" <<\'PY\'\n'
            "for row in rows:\n"
            "    print(row)\n"
            "PY\n"
        )
        blocked, desc = check_hardline_blocked(script)
        assert not blocked, desc

    @pytest.mark.parametrize(
        "script",
        [
            "echo hi\nrm -rf /",
            "echo hi\nrm -rf C:",
            "echo hi\nrm -rf ~",
            "echo hi\nrm -rf $HOME",
            'echo hi\nrm -rf "/"',
            'bash -c "rm -rf /"',
            "echo hi\nshutdown -h now",
        ],
    )
    def test_true_positives_still_blocked_across_lines(self, script: str) -> None:
        blocked, desc = check_hardline_blocked(script)
        assert blocked, f"expected block for {script!r}"
        assert desc

    @pytest.mark.parametrize(
        "script",
        [
            "rm -rf /",
            "rm -rf C:",
            "rm -rf ~",
            "rm -rf $HOME",
            "rm -rf /tmp/build",
        ],
    )
    def test_single_line_semantics_unchanged(self, script: str) -> None:
        blocked, _ = check_hardline_blocked(script)
        assert blocked == (script != "rm -rf /tmp/build")


class TestHardlinePowerCommands:
    @pytest.mark.parametrize(
        "script",
        [
            "python - <<'PY'\nreboot = True\nPY\n",
            "python - <<'PY'\nhalt = None\nPY\n",
            "cat > notes.md <<'EOF'\nshutdown -h now\nEOF\n",
            'echo "a\nshutdown -h now"',
            'echo "shutdown -h now"',
            "python -c \"print('reboot')\"",
            "halt = None",
            "reboot = True",
            "reboot() { echo hi; }",
            "shutdown: command not found",
            "echo hi; rebooted",
            "x=(reboot)",
        ],
    )
    def test_power_words_in_data_or_code_are_not_blocked(self, script: str) -> None:
        blocked, desc = check_hardline_blocked(script)
        assert not blocked, f"unexpected hardline block for {script!r}: {desc}"

    @pytest.mark.parametrize(
        "script",
        [
            "shutdown -h now",
            "shutdown",
            "reboot",
            "poweroff",
            "halt",
            "echo hi\nshutdown -h now",
            "true; reboot",
            "sudo reboot",
            "sudo -u root reboot",
            "env FOO=1 reboot",
            "nohup poweroff -h",
            "echo hi && shutdown",
            "echo hi || poweroff",
            "reboot # comment",
            'bash -c "reboot"',
            "`reboot`",
        ],
    )
    def test_power_commands_in_command_position_still_block(self, script: str) -> None:
        blocked, desc = check_hardline_blocked(script)
        assert blocked, f"expected block for {script!r}"
        assert desc and "command is blocked" in desc


# ── Per-command MSYS path conversion policy ──────────────────────────────────


class TestMsysPathConversionPolicy:
    @pytest.mark.parametrize(
        "command",
        [
            'python -m mypkg build "$in"',
            "python -c 'print(1)' /d/work/input",
            'python "/d/x/y"',
            "node app.js /d/work/input",
            "echo tasklist /FO",
            'echo "tasklist /FO"',
            "sed 's,a//,x' file.txt",
            'x="$(mktemp -d)"; python -m app "$x/input dir"',
            "customtool /FO",
            'customtool.exe "/FO"',
            "customtool.exe /d/x/y",
        ],
    )
    def test_conversion_stays_on_for_regular_commands(self, command: str) -> None:
        assert msys_path_conversion_disabled(command) is False

    @pytest.mark.parametrize(
        "command",
        [
            "tasklist /FO CSV",
            "tasklist.exe /FO CSV",
            "C:/Windows/System32/tasklist.exe /FO CSV",
            r"C:\Windows\System32\tasklist.exe /FO CSV",
            r'C:\Windows\System32\tasklist.exe /FO CSV',
            "sc query",
            "tree /F",
            "where /r C:\\src foo",
            "net use",
            "fc /b a.py b.py",
            "cd src && tasklist /FO | head -5",
            "if tasklist /FO; then echo ok; fi",
            "echo $(tasklist /FO)",
            "env FOO=1 tasklist /FO",
            "timeout 5 reg query HKLM /s",
            'bash -c "tasklist /FO"',
            "cmd /c 'tasklist /FO'",
            r"C:\Windows\System32\customtool.exe /FO",
        ],
    )
    def test_conversion_off_for_slash_flag_native_tools(self, command: str) -> None:
        assert msys_path_conversion_disabled(command) is True

    def test_tool_helper_gate_matches_bash_fix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        assert _msys_path_conversion_disabled("tasklist /FO") is True
        assert _msys_path_conversion_disabled("python app.py /d/x") is False
        monkeypatch.setattr(sys, "platform", "linux")
        assert _msys_path_conversion_disabled("tasklist /FO") is False

    def test_env_opt_out_only_when_requested(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delenv("MSYS_NO_PATHCONV", raising=False)
        monkeypatch.delenv("MSYS2_ARG_CONV_EXCL", raising=False)
        opt_out = _bash_subprocess_env(disable_path_conversion=True)
        assert opt_out["MSYS_NO_PATHCONV"] == "1"
        assert opt_out["MSYS2_ARG_CONV_EXCL"] == "*"
        convert = _bash_subprocess_env(disable_path_conversion=False)
        assert "MSYS_NO_PATHCONV" not in convert
        assert "MSYS2_ARG_CONV_EXCL" not in convert
        assert convert["MSYS2_PATH_TYPE"] == "inherit"

    def test_inherited_opt_out_removed_for_conversion_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setenv("MSYS_NO_PATHCONV", "1")
        monkeypatch.setenv("MSYS2_ARG_CONV_EXCL", "*")
        env = _bash_subprocess_env(disable_path_conversion=False)
        assert "MSYS_NO_PATHCONV" not in env
        assert "MSYS2_ARG_CONV_EXCL" not in env

    def test_bash_argv_uses_per_command_decision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kimi_cli.tools.file.bash import bash_tool, shell_common

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(bash_tool, "find_bash", lambda: "C:/Git/bin/bash.exe")
        _, env_tool = shell_common.bash_argv("tasklist /FO")
        assert env_tool.get("MSYS_NO_PATHCONV") == "1"
        _, env_python = shell_common.bash_argv("python -m app /d/x")
        assert "MSYS_NO_PATHCONV" not in env_python


class TestPersistentSessionPathConversion:
    @pytest.mark.asyncio
    async def test_interactive_startup_keeps_conservative_opt_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        session = _session(tmp_path)
        tool = _make_bash(session)
        with patch("kimi_cli.tools.file.bash.bash_tool.ProcessTask") as mock_pt:
            _configure_process_task(mock_pt)
            result = await tool(
                BashParams(cmd="python -m mypkg build", mode="interactive", cwd=str(tmp_path))
            )
        assert isinstance(result, ToolOk), result
        env = mock_pt.call_args[0][3]
        # Later input sent to the persistent session can be ``tasklist /FO``.
        assert env.get("MSYS_NO_PATHCONV") == "1"
        assert env.get("MSYS2_ARG_CONV_EXCL") == "*"

    @pytest.mark.asyncio
    async def test_background_send_keeps_conservative_opt_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        session = _session(tmp_path)
        tool = _make_bash(session)
        with patch("kimi_cli.tools.file.bash.bash_tool.ProcessTask") as mock_pt:
            _configure_process_task(mock_pt)
            result = await tool(
                BashParams(cmd="python -m mypkg build", mode="send", cwd=str(tmp_path))
            )
        assert isinstance(result, ToolOk), result
        env = mock_pt.call_args[0][3]
        assert env.get("MSYS_NO_PATHCONV") == "1"
        assert env.get("MSYS2_ARG_CONV_EXCL") == "*"

    @pytest.mark.asyncio
    async def test_one_shot_foreground_keeps_per_command_decision(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        session = _session(tmp_path)
        tool = _make_bash(session)
        with patch("kimi_cli.tools.file.bash.bash_tool.ProcessTask") as mock_pt:
            _configure_process_task(mock_pt)
            result = await tool(BashParams(cmd="python -m mypkg build", cwd=str(tmp_path)))
            python_env = mock_pt.call_args[0][3]
            result_tool = await tool(
                BashParams(cmd="tasklist /FO CSV", cwd=str(tmp_path))
            )
            tasklist_env = mock_pt.call_args[0][3]
        assert isinstance(result, ToolOk), result
        assert isinstance(result_tool, ToolOk), result_tool
        assert "MSYS_NO_PATHCONV" not in python_env
        assert tasklist_env.get("MSYS_NO_PATHCONV") == "1"


@pytest.mark.skipif(not BASH_AVAILABLE, reason="requires a real bash")
class TestMsysIntegration:
    @pytest.mark.skipif(sys.platform != "win32", reason="Git Bash path conversion")
    def test_posix_path_variable_reaches_native_python(self) -> None:
        """A POSIX path in a shell variable is converted for native python."""
        py = str(Path(sys.executable)).replace("\\", "/")
        script = (
            'd="$(mktemp -d "$PWD/.msys_check_XXXXXX")"\n'
            'mkdir -p "$d/input dir α"\n'
            f'"{py}" -c \'import os, sys; print("OK" if os.path.isdir(sys.argv[1]) '
            'else "MISSING:" + sys.argv[1])\' "$d/input dir α"\n'
            f'"{py}" -c "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)" "$d"\n'
        )
        import subprocess

        argv, env = _bash_argv_env(script)
        assert "MSYS_NO_PATHCONV" not in env
        proc = subprocess.run(
            [BASH_PATH or "bash", *argv],
            capture_output=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert "OK" in proc.stdout, (proc.stdout, proc.stderr)

    @pytest.mark.skipif(sys.platform != "win32", reason="tasklist is Windows-only")
    def test_slash_flag_tool_receives_verbatim_switch(self) -> None:
        import subprocess

        script = "tasklist /FO CSV /NH | head -1"
        argv, env = _bash_argv_env(script)
        assert env.get("MSYS_NO_PATHCONV") == "1"
        proc = subprocess.run(
            [BASH_PATH or "bash", *argv],
            capture_output=True,
            timeout=120,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert "," in proc.stdout, proc.stdout


# ── Exit-code hints ───────────────────────────────────────────────────────────


class TestExitHints:
    def test_git_usage_exit_129_is_not_a_signal(self) -> None:
        output = (
            "warning: Not a git repository. Use --no-index to compare two paths\n"
            "usage: git diff --no-index [<options>] <path> <path>"
        )
        assert shell_exit_hint("bash", "git diff -- src/", 129, output) is None

    def test_native_program_exit_129_is_not_a_signal(self) -> None:
        assert shell_exit_hint("bash", "git status", 129, "") is None
        assert shell_exit_hint("bash", "python app.py", 143, "") is None

    def test_error_output_suppresses_signal_hint(self) -> None:
        assert shell_exit_hint("bash", "sleep 5", 129, "usage: sleep\n") is None
        assert shell_exit_hint("bash", "sleep 5", 130, "fatal: boom\n") is None

    def test_real_signal_death_still_explained(self) -> None:
        hint = shell_exit_hint("bash", "sleep 100", 143, "")
        assert hint is not None and "SIGTERM" in hint


# ── Failure hint: created path / changed directory ───────────────────────────


class TestSuggestFailureHint:
    def test_created_path_gets_qualified_hint(self, tmp_path: Path) -> None:
        command = (
            "mkdir -p .scratch && cd .scratch && echo hi\n"
            "cd .scratch && python -m app"
        )
        output = "bash: line 2: cd: .scratch: No such file or directory"
        hint = suggest_failure_hint(output, command, tmp_path)
        assert hint is not None
        assert "already created it earlier with `mkdir`" in hint
        assert "does not exist" not in hint

    def test_directory_change_qualifies_relative_missing_path(self, tmp_path: Path) -> None:
        hint = suggest_failure_hint(
            "cat: missing.txt: No such file or directory",
            "cd sub && cat missing.txt",
            tmp_path,
        )
        assert hint is not None
        assert "already changed directory" in hint
        assert "does not exist" not in hint

    def test_cd_after_the_failing_reference_is_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        (tmp_path / "notes.txt").write_text("x\n", encoding="utf-8")
        hint = suggest_failure_hint(
            "cat: notes.ts: No such file or directory",
            "cat notes.ts && cd sub",
            tmp_path,
        )
        # The ``cd`` runs only after the failing ``cat``: keep the concrete
        # suggestion instead of the misleading "already changed directory".
        assert hint is not None
        assert "notes.txt" in hint
        assert "already changed directory" not in hint

    def test_cd_inside_a_heredoc_body_is_ignored(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        hint = suggest_failure_hint(
            "cat: missing.txt: No such file or directory",
            "cat missing.txt <<'EOF'\ncd sub\nEOF",
            tmp_path,
        )
        assert hint is None or "already changed directory" not in hint

    def test_path_inside_a_created_directory_uses_specific_wording(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "out").mkdir()
        hint = suggest_failure_hint(
            "cat: out/missing.txt: No such file or directory",
            "mkdir -p out && cat out/missing.txt",
            tmp_path,
        )
        assert hint is not None
        assert "inside a directory the command created earlier with `mkdir`" in hint
        assert "already created it earlier" not in hint

    def test_plain_missing_file_still_suggests(self, tmp_path: Path) -> None:
        (tmp_path / "solution.py").write_text("x = 1\n", encoding="utf-8")
        hint = suggest_failure_hint(
            "cat: solution.p: No such file or directory", "cat solution.p", tmp_path
        )
        assert hint is not None and "solution.py" in hint


# ── workdir / cwd and max_output_tokens ──────────────────────────────────────


class TestBashWorkdir:
    def test_schema_accepts_cwd_alias_and_hides_max_output_tokens(self) -> None:
        props = BashParams.model_json_schema()["properties"]
        assert "workdir" in props
        assert "cwd" not in props
        assert "max_output_tokens" not in props
        assert BashParams(cmd="echo hi", workdir=".").cwd == "."
        assert BashParams(cmd="echo hi", max_output_tokens=2048).max_output_tokens == 2048

    def test_resolve_workdir_validates_directory(self, tmp_path: Path) -> None:
        resolved, error = Bash._resolve_workdir(str(tmp_path))
        assert error is None and resolved is not None
        assert Path(resolved) == tmp_path

        _resolved, missing_err = Bash._resolve_workdir(str(tmp_path / "missing"))
        assert missing_err is not None and missing_err.brief == "Invalid workdir"

        file_path = tmp_path / "file.txt"
        file_path.write_text("x", encoding="utf-8")
        _resolved, file_err = Bash._resolve_workdir(str(file_path))
        assert file_err is not None and "not a directory" in file_err.message

    @pytest.mark.asyncio
    async def test_workdir_is_passed_to_process_task(self, tmp_path: Path) -> None:
        session = _session()
        tool = _make_bash(session)
        with patch("kimi_cli.tools.file.bash.bash_tool.ProcessTask") as mock_pt:
            _configure_process_task(mock_pt)
            result = await tool(BashParams(cmd="echo hi", workdir=str(tmp_path)))
        assert isinstance(result, ToolOk), result
        assert mock_pt.call_args[0][2] == str(tmp_path)

    @pytest.mark.asyncio
    async def test_invalid_workdir_rejected_before_spawn(self, tmp_path: Path) -> None:
        session = _session()
        with patch(
            "kimi_cli.tools.file.bash.bash_tool._should_enable_bash", return_value=True
        ), patch(
            "kimi_cli.tools.file.bash.bash_tool.find_bash", return_value="bash"
        ), patch(
            "kimi_cli.tools.file.bash.bash_tool.ProcessTask"
        ) as process_task_cls:
            tool = Bash(session=session)
            result = await tool(
                BashParams(cmd="echo hi", workdir=str(tmp_path / "missing"))
            )
        assert isinstance(result, ToolError)
        assert result.brief == "Invalid workdir"
        process_task_cls.assert_not_called()

    def test_max_output_tokens_not_reported_as_unsupported(self) -> None:
        from kimi_cli.soul.toolset import _unsupported_argument_keys

        assert (
            _unsupported_argument_keys(
                BashParams, {"cmd": "echo hi", "max_output_tokens": 256, "cwd": "."}
            )
            == []
        )


# ── Bash silent no-op edit warning ───────────────────────────────────────────


class TestEditLikeDetection:
    @pytest.mark.parametrize(
        "command",
        [
            "sed -i 's/a/b/' src/a.py",
            "python - <<'PY'\ns = open('a.py').read()\ns = s.replace('x', 'y')\nopen('a.py','w').write(s)\nPY",
            "python -c \"p.write_text('x')\"",
            "cat > src/a.js <<'EOF'\nconsole.log(1)\nEOF",
            "cp a.py b.py",
            "mv a.py b.py",
            "echo hi > src/a.py",
            "node -e \"s = s.replace('a','b'); fs.writeFileSync('x.js', s)\"",
            "cd src && sed -i 's/a/b/' a.py",
            "echo hi | tee src/a.js",
            "find . -name '*.tmp' -delete",
            "bash -c 'python -c \"p.write_text(1)\"'",
        ],
    )
    def test_edit_like_commands(self, command: str) -> None:
        assert is_edit_like_command(command) is True

    @pytest.mark.parametrize(
        "command",
        [
            "pytest -q",
            "echo hi",
            "grep -n 'write_text' src/a.py",
            "grep 's.replace(' src/a.py",
            'grep -n "open(p, \'w\')" src/a.py',
            'rg "write_text(" src',
            'grep -n "sed -i" docs/',
            'grep -n "cp " docs/',
            "grep -n cp docs",
            "cd src && grep -n cp a.py",
            "cat src/a.py | grep -n cp docs",
            "ls -la src",
            "find . -name '*.py'",
            "diff a.py b.py",
            "echo \"open(p, 'w')\"",
            "cat <<'EOF'\nopen('a','w')\nEOF",
            "sed -n 's/a/b/p' file.py",
            "python -c 'print(1)'",
        ],
    )
    def test_non_edit_commands(self, command: str) -> None:
        assert is_edit_like_command(command) is False


class TestSkipNoopWarning:
    @pytest.mark.parametrize(
        "command",
        [
            "python -m build --outdir dist/out",
            "echo hi > .bench-tmp/out.txt",
            "sed -i s/a/b/ .kimix_cache/x",
            "python -c \"open('node_modules/x.js','w')\"",
            "mkdir -p build && echo x > build/a.txt",
            "sed -i s/a/b/ /tmp/x",
            "sed -i s/a/b/ C:\\Windows\\Temp\\x",
            "cp a.py /d/other/place/b.py",
        ],
    )
    def test_skip_for_pruned_dirs_and_outside_absolute_paths(
        self, tmp_path: Path, command: str
    ) -> None:
        assert should_skip_noop_warning(command, tmp_path) is True

    def test_keep_for_paths_in_the_workspace(self, tmp_path: Path) -> None:
        inside = str(tmp_path).replace("\\", "/")
        assert should_skip_noop_warning("sed -i 's/a/b/' src/a.py", tmp_path) is False
        assert should_skip_noop_warning("cp a.py b.py", tmp_path) is False
        assert should_skip_noop_warning(f"sed -i s/a/b/ {inside}/src/a.py", tmp_path) is False
        assert should_skip_noop_warning("python -c \"open('src/mod.js','w')\"", tmp_path) is False


class TestWorkspaceSnapshot:
    def test_snapshot_prunes_dependency_and_cache_dirs(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.py").write_text("a = 1\n", encoding="utf-8")
        for pruned in ("node_modules", ".git", ".venv", "__pycache__", "dist"):
            directory = tmp_path / pruned
            directory.mkdir()
            (directory / "junk.txt").write_text("x", encoding="utf-8")
        snapshot = snapshot_workspace(tmp_path)
        assert snapshot is not None
        assert list(snapshot) == ["src/a.py"]

    def test_noop_after_identical_rewrite(self, tmp_path: Path) -> None:
        target = tmp_path / "src.py"
        target.write_text("value = 1\n", encoding="utf-8")
        before = snapshot_workspace(tmp_path)
        # Rewriting identical bytes bumps mtime but not the content digest.
        target.write_text("value = 1\n", encoding="utf-8")
        after = snapshot_workspace(tmp_path)
        assert diff_workspace_snapshots(before or {}, after or {}) == []
        assert workspace_change_note([]) == EDIT_NOOP_WARNING
        assert "<system-warning>" in EDIT_NOOP_WARNING
        assert "no file in the workspace changed" in EDIT_NOOP_WARNING

    def test_real_change_lists_relative_paths(self, tmp_path: Path) -> None:
        target = tmp_path / "src.py"
        target.write_text("value = 1\n", encoding="utf-8")
        before = snapshot_workspace(tmp_path)
        target.write_text("value = 2\n", encoding="utf-8")
        (tmp_path / "new.py").write_text("new = True\n", encoding="utf-8")
        after = snapshot_workspace(tmp_path)
        changed = diff_workspace_snapshots(before or {}, after or {})
        assert changed == ["new.py", "src.py"]
        note = workspace_change_note(changed)
        assert "src.py" in note and "new.py" in note


@pytest.mark.skipif(not BASH_AVAILABLE, reason="requires a real bash")
class TestBashNoopWarningIntegration:
    @pytest.mark.asyncio
    async def test_noop_replacement_appends_warning(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        target = tmp_path / "src" / "mod.js"
        source = (
            "function f(flag, fallback) {\n"
            "  if (!flag) return null\n"
            "  return fallback\n"
            "}\n"
        )
        target.write_text(source, encoding="utf-8")
        py = str(Path(sys.executable)).replace("\\", "/")
        command = (
            f'"{py}" - <<\'PY\'\n'
            "p = 'src/mod.js'\n"
            "s = open(p, encoding='utf-8').read()\n"
            "s = s.replace('    if (!flag) return null\\n', '    if (!flag) return fallback\\n', 1)\n"
            "open(p, 'w', encoding='utf-8').write(s)\n"
            "PY\n"
        )
        # PR-E S-A: shell foreground output is clean combined text (no injected
        # <system-warning> noop notes); workspace_change pure helpers remain
        # covered by TestWorkspaceSnapshot above.
        tool = _make_bash(_session(tmp_path))
        result = await tool(BashParams(cmd=command, cwd=str(tmp_path)))
        assert isinstance(result, ToolOk), result
        assert "<system" not in result.output
        assert result.message == ""
        # The file is really unchanged (wrong indentation).
        assert "return null" in target.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_real_edit_reports_changed_files(self, tmp_path: Path) -> None:
        (tmp_path / "src").mkdir()
        target = tmp_path / "src" / "mod.js"
        source = (
            "function f(flag, fallback) {\n"
            "  if (!flag) return null\n"
            "  return fallback\n"
            "}\n"
        )
        target.write_text(source, encoding="utf-8")
        py = str(Path(sys.executable)).replace("\\", "/")
        command = (
            f'"{py}" - <<\'PY\'\n'
            "p = 'src/mod.js'\n"
            "s = open(p, encoding='utf-8').read()\n"
            "s = s.replace('  if (!flag) return null\\n', '  if (!flag) return fallback\\n', 1)\n"
            "open(p, 'w', encoding='utf-8').write(s)\n"
            "PY\n"
        )
        tool = _make_bash(_session(tmp_path))
        result = await tool(BashParams(cmd=command, cwd=str(tmp_path)))
        assert isinstance(result, ToolOk), result
        assert "<system" not in result.output
        assert result.brief == "Command succeeded"
        assert "  if (!flag) return fallback" in target.read_text(encoding="utf-8")

    @pytest.mark.asyncio
    async def test_write_to_pruned_directory_does_not_warn(self, tmp_path: Path) -> None:
        (tmp_path / "dist").mkdir()
        tool = _make_bash(_session(tmp_path))
        result = await tool(
            BashParams(cmd="echo hi > dist/out.txt", cwd=str(tmp_path))
        )
        assert isinstance(result, ToolOk), result
        assert "no file in the workspace changed" not in result.output
        assert (tmp_path / "dist" / "out.txt").exists()

    @pytest.mark.asyncio
    async def test_workdir_executes_in_directory(self, tmp_path: Path) -> None:
        (tmp_path / "sub").mkdir()
        tool = _make_bash(_session(tmp_path))
        result = await tool(BashParams(cmd="pwd", cwd=str(tmp_path / "sub")))
        assert isinstance(result, ToolOk), result
        assert "sub" in result.output


class TestWorkspaceSnapshotsOffEventLoop:
    @pytest.mark.asyncio
    async def test_sa_foreground_skips_workspace_snapshot_scan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # PR-E S-A clean returns no longer append workspace-diff footers to
        # shell stdout, so the foreground hot path never snapshots the workspace.
        from kimi_cli.tools.file.bash import bash_tool

        def fake_snapshot(work_dir: Any) -> dict[str, tuple[int, int, str]]:
            raise AssertionError("S-A foreground must not snapshot workspace")

        monkeypatch.setattr(bash_tool, "is_edit_like_command", lambda command: True)
        monkeypatch.setattr(bash_tool, "snapshot_workspace", fake_snapshot)
        tool = _make_bash(_session(tmp_path))
        with patch("kimi_cli.tools.file.bash.bash_tool.ProcessTask") as mock_pt:
            _configure_process_task(mock_pt)
            result = await tool(BashParams(cmd="echo hi", cwd=str(tmp_path)))
        assert isinstance(result, ToolOk), result
        assert result.output == "mock output"
