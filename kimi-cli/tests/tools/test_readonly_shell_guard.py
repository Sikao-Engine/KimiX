"""Tests for the read-only shell command guard (explore subagents / read_only).

Explore subagents load the real ``bash`` / ``pwsh`` tools so read-only
inspection commands work, while every mutating or ambiguous command is blocked
before any process is spawned.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from kimi_cli.soul.agent import Runtime
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams
from kimi_cli.tools.file.bash.pwsh_tool import Powershell, PowershellParams
from kimi_cli.tools.file.bash.safety import (
    check_read_only_command,
    read_only_command_violation,
)


@pytest.mark.parametrize(
    "command",
    [
        "git status",
        "git status --porcelain",
        "git log --oneline -5",
        "git diff --stat",
        "git show HEAD:foo.py",
        "git -C sub status",
        "git branch -a",
        "git branch --show-current",
        "git remote -v",
        "git tag -l",
        "git config --get user.name",
        "git stash list",
        "git symbolic-ref --short HEAD",
        "git log | head -5",
        "ls -la src",
        "ls 2>/dev/null",
        "cat file 2>&1",
        "find . -name '*.py' -print",
        "wc -l README.md",
        "head -20 file.txt | tail -5",
        "rg TODO src",
        "grep -n foo file.txt",
        "python -c \"print('hello')\"",
        "python --version",
        "cd src && ls",
        "rtk git status",
        "FOO=1 ls",
    ],
)
def test_bash_read_only_allows_inspection_commands(command: str) -> None:
    assert read_only_command_violation(command, shell="bash") is None


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf build",
        "touch new.txt",
        "mkdir dir",
        "cp a b",
        "mv a b",
        "ls > out.txt",
        "ls >> out.txt",
        "ls 2> err.txt",
        "cat < file",
        "sed -i s/a/b/ file",
        "awk '{print}' file",
        "find . -delete",
        "find . -exec rm {} ;",
        "sort -o out.txt file",
        "sort -oout.txt file",
        "uniq a out.txt",
        "ls $(pwd)",
        "ls `pwd`",
        "ls && rm file",
        "ls &",
        "(cd src && rm x)",
        "sh -c ls",
        "xargs rm",
        "git commit -m x",
        "git checkout main",
        "git branch new-branch",
        "git push",
        "git tag v1",
        "git config user.name Bob",
        "git stash",
        "git stash drop",
        "git restore file",
        "git reflog expire --all",
        "git diff --output=x.patch",
        "python -c \"open('x','w').write('hi')\"",
        "python -c \"import os; os.system('rm x')\"",
        "python script.py",
    ],
)
def test_bash_read_only_blocks_mutations(command: str) -> None:
    violation = read_only_command_violation(command, shell="bash")
    assert violation is not None, f"expected {command!r} to be blocked"
    assert check_read_only_command(command, shell="bash") == violation


@pytest.mark.parametrize(
    "command",
    [
        "Get-ChildItem -Recurse | Select-String TODO",
        "Get-Content README.md | Select-Object -First 10",
        "Get-Location",
        "ls src; pwd",
        "Test-Path foo.txt",
        "cat file | Measure-Object",
        "git status",
        "git log -5",
        "python -c \"print(1)\"",
        "Get-ChildItem 2>$null",
        "cd src; Get-ChildItem",
        "Compare-Object $a $b",
    ],
)
def test_pwsh_read_only_allows_inspection_commands(command: str) -> None:
    assert read_only_command_violation(command, shell="pwsh") is None


@pytest.mark.parametrize(
    "command",
    [
        "Remove-Item foo",
        "Set-Content foo bar",
        "Add-Content foo bar",
        "New-Item -ItemType File foo",
        "Out-File foo",
        "Get-ChildItem > out.txt",
        "Get-ChildItem 2> err.txt",
        "Get-ChildItem | ForEach-Object { Remove-Item $_ }",
        "Where-Object { Remove-Item $_ }",
        "Invoke-WebRequest http://x",
        "Start-Process cmd",
        "Stop-Process -Id 1",
        "git checkout main",
        "git commit -m x",
        "$x = Remove-Item foo",
        "& Remove-Item foo",
        "Get-ChildItem $(Remove-Item x)",
        "Copy-Item a b",
    ],
)
def test_pwsh_read_only_blocks_mutations(command: str) -> None:
    violation = read_only_command_violation(command, shell="pwsh")
    assert violation is not None, f"expected {command!r} to be blocked"


def test_check_read_only_command_alias_and_unknown_shell() -> None:
    assert read_only_command_violation("   ", shell="bash") is None
    assert read_only_command_violation("ls", shell="cmd") is not None
    assert check_read_only_command is read_only_command_violation


def test_bash_tool_blocks_mutations_for_explore_runtime(
    runtime: Runtime, session
) -> None:
    explore_runtime = replace(runtime, subagent_type="explore")
    try:
        tool = Bash(session, explore_runtime)
    except SkipThisTool:
        pytest.skip("bash is unavailable on this host")

    assert tool._is_read_only_shell() is True
    assert tool._read_only_blocked("git status", mode="execute", task_id=None) is None
    assert tool._read_only_blocked("rm -rf .", mode="execute", task_id=None) is not None
    assert (
        tool._read_only_blocked("git status", mode="send", task_id=None) is not None
    )
    assert (
        tool._read_only_blocked("git status", mode="execute", task_id="job-1")
        is not None
    )


async def test_bash_tool_call_returns_error_before_spawning(
    runtime: Runtime, session
) -> None:
    explore_runtime = replace(runtime, subagent_type="explore")
    try:
        tool = Bash(session, explore_runtime)
    except SkipThisTool:
        pytest.skip("bash is unavailable on this host")

    result = await tool(BashParams(cmd="rm -rf build"))
    assert result.is_error
    assert result.brief == "Read-only shell guard"
    assert "Blocked (read-only guard)" in result.message


def test_root_runtime_shell_is_not_restricted(runtime: Runtime, session) -> None:
    assert runtime.subagent_type is None
    assert not runtime.read_only
    try:
        tool = Bash(session, runtime)
    except SkipThisTool:
        pytest.skip("bash is unavailable on this host")
    assert tool._is_read_only_shell() is False
    assert tool._read_only_blocked("rm -rf build", mode="execute", task_id=None) is None


def test_pwsh_tool_blocks_mutations_for_explore_runtime(
    runtime: Runtime, session
) -> None:
    explore_runtime = replace(runtime, subagent_type="explore")
    try:
        tool = Powershell(session, explore_runtime)
    except SkipThisTool:
        pytest.skip("pwsh is unavailable on this host")

    assert tool._is_read_only_shell() is True
    assert tool._read_only_blocked("git status", mode="execute", task_id=None) is None
    assert (
        tool._read_only_blocked("Remove-Item x", mode="execute", task_id=None)
        is not None
    )
    assert (
        tool._read_only_blocked("git status", mode="send", task_id=None) is not None
    )


async def test_pwsh_tool_call_returns_error_before_spawning(
    runtime: Runtime, session
) -> None:
    explore_runtime = replace(runtime, subagent_type="explore")
    try:
        tool = Powershell(session, explore_runtime)
    except SkipThisTool:
        pytest.skip("pwsh is unavailable on this host")

    result = await tool(PowershellParams(command="Remove-Item x"))
    assert result.is_error
    assert result.brief == "Read-only shell guard"
    assert "Blocked (read-only guard)" in result.message


def test_read_only_runtime_flag_is_also_guarded(runtime: Runtime, session) -> None:
    readonly_runtime = replace(runtime, read_only=True)
    try:
        tool = Bash(session, readonly_runtime)
    except SkipThisTool:
        pytest.skip("bash is unavailable on this host")
    assert tool._is_read_only_shell() is True
    assert tool._read_only_blocked("ls", mode="execute", task_id=None) is None
    assert tool._read_only_blocked("touch x", mode="execute", task_id=None) is not None
