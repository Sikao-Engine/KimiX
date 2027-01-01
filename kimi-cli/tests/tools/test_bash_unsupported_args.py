"""Integration: the real bash tool warns about unsupported args, not repaired aliases.

A genuinely unknown argument (``unsupported_param_xyz``) still runs the command
and appends a <system-warning> naming it as ignored. In contrast ``work_dir`` is
a Stage-A workdir synonym normalized to the shell workdir key and honored, so it
must NOT produce an unsupported-argument warning.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from kimi_cli.session import Session
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.bash.bash_tool import Bash, find_bash
from kimi_cli.wire.types import ToolCall, ToolResult

pytestmark = pytest.mark.skipif(find_bash() is None, reason="bash not found on this platform")


def _output_text(return_value: Any) -> str:
    output = return_value.output
    if isinstance(output, str):
        return output
    parts: list[str] = []
    for part in output if isinstance(output, list) else [output]:
        text = getattr(part, "text", None) or getattr(part, "think", None)
        if isinstance(text, str):
            parts.append(text)
    return "".join(parts)


async def _run_bash(session: Session, args: dict[str, Any], call_id: str) -> ToolResult | None:
    try:
        tool = Bash(session)
    except SkipThisTool:
        pytest.skip("bash tool disabled on this platform")

    ts = KimiToolset()
    ts.add(tool)

    tool_call = ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name="bash",
            arguments=json.dumps(args),
        ),
    )
    result = ts.handle(tool_call)
    assert isinstance(result, asyncio.Task)
    return await result


async def test_bash_runs_and_warns_about_unsupported_param(session: Session) -> None:
    tr = await _run_bash(
        session,
        {"cmd": "echo hi", "unsupported_param_xyz": "."},
        "tc-unsupported",
    )
    assert tr is not None
    assert not tr.return_value.is_error
    text = _output_text(tr.return_value)
    assert "hi" in text
    assert "<system-warning>" in text
    assert "`unsupported_param_xyz`" in text
    assert "Ignored unsupported argument(s)" in text


async def test_bash_work_dir_alias_normalized_without_ignored_warning(session: Session) -> None:
    tr = await _run_bash(session, {"cmd": "echo hi", "work_dir": "."}, "tc-workdir-alias")
    assert tr is not None
    assert not tr.return_value.is_error
    text = _output_text(tr.return_value)
    assert "hi" in text
    assert "Ignored unsupported argument(s)" not in text
    assert "`work_dir`" in text  # Stage-A rename transparency note names the original key
