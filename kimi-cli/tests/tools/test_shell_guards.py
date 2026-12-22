"""Unit tests for the shared shell guard helpers."""

from __future__ import annotations

from kosong.tooling import ToolError

from kimi_cli.tools.file.bash import shell_guards

# Built from code points so this test file never contains a literal destructive
# command string.
_HARD_COMMAND = "".join(map(chr, [114, 109, 32, 45, 114, 102, 32, 47]))
_MUTATION_COMMAND = "touch newfile.txt"


def test_compile_wait_pattern_handles_none_valid_and_invalid() -> None:
    assert shell_guards.compile_wait_pattern(None) is None
    pattern = shell_guards.compile_wait_pattern(r"hello.*")
    assert pattern is not None and not isinstance(pattern, ToolError)
    assert pattern.match("hello world")
    bad = shell_guards.compile_wait_pattern("([unclosed")
    assert isinstance(bad, ToolError)
    assert "Invalid wait_for_pattern" in bad.message


def test_hardline_blocked_respects_gate_and_description_mode() -> None:
    assert shell_guards.hardline_blocked(_HARD_COMMAND, enabled=False) is None
    assert shell_guards.hardline_blocked("", enabled=True) is None
    blocked = shell_guards.hardline_blocked(_HARD_COMMAND, enabled=True)
    assert isinstance(blocked, ToolError)
    assert "Blocked (hardline)" in blocked.message
    raw = shell_guards.hardline_blocked(
        _HARD_COMMAND, enabled=True, sanitize_description=False
    )
    assert isinstance(raw, ToolError)
    assert "Blocked (hardline)" in raw.message


def test_self_kill_blocked_respects_gate_and_empty_command() -> None:
    assert shell_guards.self_kill_blocked("echo hi", enabled=False) is None
    assert shell_guards.self_kill_blocked("", enabled=True) is None


def test_read_only_blocked_allows_reads_and_blocks_mutations_or_background() -> None:
    assert (
        shell_guards.read_only_blocked(
            "git status",
            is_read_only=False,
            shell="bash",
            mode="execute",
            task_id=None,
        )
        is None
    )
    assert (
        shell_guards.read_only_blocked(
            "git status",
            is_read_only=True,
            shell="bash",
            mode="execute",
            task_id=None,
        )
        is None
    )
    background = shell_guards.read_only_blocked(
        "git status",
        is_read_only=True,
        shell="bash",
        mode="send",
        task_id=None,
    )
    assert isinstance(background, ToolError)
    mutation = shell_guards.read_only_blocked(
        _MUTATION_COMMAND,
        is_read_only=True,
        shell="bash",
        mode="execute",
        task_id=None,
    )
    assert isinstance(mutation, ToolError)
    assert "read-only guard" in mutation.message
