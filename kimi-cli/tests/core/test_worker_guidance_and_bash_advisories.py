"""Default soft workflow guidance, scripted-edit evidence and the advisory
repeated-command nudge.

The prompt guidance is plain text (no hard gate), the edit tool reports a
zero-replacement scripted edit instead of claiming success, and a repeated
shell command gets one advisory note without stopping the turn.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from kimi_cli.config import LoopControl
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue


def _worker_prompt(guidance: bool | None, tool_guidance: bool | None = None) -> str:
    from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

    control_kwargs: dict[str, bool] = {}
    if guidance is not None:
        control_kwargs["worker_guidance_enabled"] = guidance
    if tool_guidance is not None:
        control_kwargs["tool_guidance_enabled"] = tool_guidance
    control = SimpleNamespace(**control_kwargs)
    prompt_fn = get_system_prompt(
        yolo=True, work_dir="C:/ws", agent_role=SystemPromptType.Worker
    )
    return prompt_fn(
        SimpleNamespace(
            config=SimpleNamespace(loop_control=control),
            builtin_args=SimpleNamespace(
                KIMI_OS="Windows", KIMI_WORK_DIR="C:/ws", KIMI_SKILLS=""
            ),
        )
    )


def test_worker_guidance_default_on_while_gates_stay_off() -> None:
    control = LoopControl()
    # Soft prompt guidance is on by default; every hard/advisory gate stays off.
    assert control.worker_guidance_enabled is True
    assert control.tool_guidance_enabled is True
    assert control.verification_gate_enabled is False
    assert control.convergence_gate_enabled is False


def test_default_prompt_carries_generic_workflow_lessons() -> None:
    prompt = _worker_prompt(None)
    for fragment in (
        "Never claim a test/command passed unless you ran it in this session and observed exit 0",
        "reproduce the failure first (red)",
        "never weaken or rewrite a test expectation to match the implementation",
        "replacements > 0",
        "buffers/stacks",
        "cite only commands/tests actually run in this session with their observed exit codes",
        "Once a targeted test passes after your last edit, stop",
    ):
        assert fragment in prompt, f"missing prompt guidance: {fragment!r}"
    # Opt-out remains available for ablations.
    assert "Never claim a test/command passed" not in _worker_prompt(False)


def test_tool_guidance_default_on_and_independent_from_worker_guidance() -> None:
    assert "# Tool guidance" in _worker_prompt(None, None)
    # Tool guidance off does not disable sp_worker_core workflow lessons.
    tg_off = _worker_prompt(None, False)
    assert "# Tool guidance" not in tg_off
    assert "Never claim a test/command passed" in tg_off
    # Worker guidance off does not disable Tool guidance.
    wg_off = _worker_prompt(False, None)
    assert "# Tool guidance" in wg_off
    assert "Never claim a test/command passed" not in wg_off


def test_edit_tool_reports_zero_replacements_for_indentation_mismatch() -> None:
    from kimi_cli.tools.file.edit.modes.replace import ReplaceModeExecutor
    from kimi_cli.tools.file.edit.params import ReplaceEditItem

    executor = ReplaceModeExecutor()
    content = "function f() {\n  if (!flag) return fallback\n}\n"
    unchanged, count, _suggestion = executor._apply_edit(
        content,
        ReplaceEditItem(
            old="    if (!flag) return fallback\n",
            new="    if (!flag) return other\n",
            match_mode="exact",
        ),
    )
    assert count == 0 and unchanged == content

    updated, count_ok, _suggestion = executor._apply_edit(
        content,
        ReplaceEditItem(
            old="  if (!flag) return fallback\n",
            new="  if (!flag) return other\n",
            match_mode="exact",
        ),
    )
    assert count_ok == 1 and updated != content and "return other" in updated

    # A duplicate exact anchor without replace_all is an error, not a silent
    # first-occurrence replacement.
    duplicated, dup_count, dup_suggestion = executor._apply_edit(
        "x x x\n",
        ReplaceEditItem(old="x", new="Y", match_mode="exact"),
    )
    assert dup_count == 0 and duplicated == "x x x\n"
    assert dup_suggestion is not None and dup_suggestion.startswith("ambiguous match")


class _BashParams(BaseModel):
    cmd: str = ""


class _EchoBash(CallableTool2[_BashParams]):
    name: str = "bash"
    description: str = "Dummy bash tool."
    params: type[_BashParams] = _BashParams

    async def __call__(self, params: _BashParams) -> ToolReturnValue:
        return ToolOk(output="ok")


def _call(call_id: str, name: str, arguments: dict[str, Any]):
    from kimi_cli.wire.types import ToolCall

    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=json.dumps(arguments)),
    )


@pytest.mark.asyncio
async def test_repeated_shell_command_gets_advisory_once_at_three() -> None:
    from kimi_cli.soul.toolset import KimiToolset

    toolset = KimiToolset()
    toolset.add(_EchoBash())
    outputs: list[str] = []
    for index, command in enumerate(("pytest  -q", "pytest -q", "pytest -q")):
        result = await toolset.handle(_call(f"tc-{index}", "bash", {"cmd": command}))
        output = result.return_value.output
        text = output if isinstance(output, str) else str(output)
        outputs.append(f"{result.return_value.message}\n{text}")
    assert "Same command has run" not in outputs[0]
    assert "Same command has run" not in outputs[1]
    assert "Same command has run 3 times this turn" in outputs[2]
    # Advisory only: never forces the turn to stop.
    assert not toolset.force_stop_turn
