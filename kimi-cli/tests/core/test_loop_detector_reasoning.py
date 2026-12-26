"""Loop-detector reasoning-reset regression tests (Phase 2 §2.9).

A reasoning (thinking) block must NOT reset identical-failure counts: a model
that emits a thinking token between identical failing calls could otherwise
loop forever. Progress with reasoning (a non-error result, or a changed error
signature) still resets the ordinary repeat ladders.
"""

from __future__ import annotations

import asyncio
import inspect
from typing import Any

import pytest
from pydantic import BaseModel

from kimi_cli.soul.toolset import KimiToolset
from kosong.message import ToolCall
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

FAIL_ARGS = '{"value":"x"}'


class _Params(BaseModel):
    value: str = ""


class _MutableTool(CallableTool2[_Params]):
    """Tool whose success/error message can be changed between steps."""

    name = "MutableTool"
    description = "Mutable failure tool for loop tests."
    params = _Params

    def __init__(self) -> None:
        super().__init__()
        self.should_fail = True
        self.message = "boom: same failure"

    async def __call__(self, params: _Params) -> ToolReturnValue:
        if self.should_fail:
            return ToolError(message=self.message, brief="failed", output="")
        return ToolOk(output=f"ok {params.value}")


async def _step(
    toolset: KimiToolset,
    tool: _MutableTool,
    index: int,
    *,
    args: str = FAIL_ARGS,
    previous: list[tuple[str, str]] | None = None,
) -> list[Any]:
    """Run one real tool step and return the mutable result list."""
    if index == 0:
        toolset.begin_step([], step_no=1, turn_id="turn-1")
    else:
        prev = previous if previous is not None else [(tool.name, args)]
        toolset.begin_step(prev, step_no=index + 1, turn_id="turn-1")
    call = ToolCall(
        id=f"call-{index}",
        function=ToolCall.FunctionBody(name=tool.name, arguments=args),
    )
    result = toolset.handle(call)
    if inspect.isawaitable(result):
        result = await result
    toolset.end_step()
    return [result]


@pytest.mark.asyncio
async def test_explicit_opt_out_leaves_identical_tool_errors_alone(runtime) -> None:
    runtime.config.loop_control.tool_loop_guard_enabled = False
    toolset = KimiToolset(runtime=runtime)
    tool = _MutableTool()
    toolset.add(tool)
    for i in range(6):
        results = await _step(toolset, tool, i)
        toolset.record_step_outcomes(results, has_reasoning=True)
        assert results[0].return_value.is_error
        assert results[0].return_value.output == ""
        assert results[0].return_value.message == tool.message
        assert not toolset.force_stop_turn


@pytest.mark.asyncio
async def test_reasoning_never_resets_identical_failure_counts_warn3_stop5() -> None:
    toolset = KimiToolset()
    tool = _MutableTool()
    toolset.add(tool)

    # Step 1..2: identical failures with reasoning -> count must keep growing.
    for i in range(2):
        results = await _step(toolset, tool, i)
        toolset.record_step_outcomes(results, has_reasoning=True)
        assert toolset._failure_signature_count == i + 1, (
            "reasoning must never reset identical-failure counts"
        )
        assert not toolset.force_stop_turn

    # Normal repeat history also survives (no blind reset without progress).
    assert len(toolset._turn_call_history) == 2

    # Step 3: targeted warning attached to the failing tool result.
    results = await _step(toolset, tool, 2)
    toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 3
    assert not toolset.force_stop_turn
    warning_text = str(results[0].return_value.output) + str(results[0].return_value.message)
    assert "Repeated identical failure" in warning_text

    # Step 4: count 4, still only one warning threshold passed.
    results = await _step(toolset, tool, 3)
    toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 4
    assert not toolset.force_stop_turn

    # Step 5: force-stop escalation.
    results = await _step(toolset, tool, 4)
    toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 5
    assert toolset.force_stop_turn is True
    assert toolset.force_stop_reason == "identical-failure"
    stop_text = str(results[0].return_value.output) + str(results[0].return_value.message)
    assert "Repeated identical failure loop detected" in stop_text


@pytest.mark.asyncio
async def test_changed_error_signature_with_reasoning_counts_as_progress() -> None:
    toolset = KimiToolset()
    tool = _MutableTool()
    toolset.add(tool)

    # Two identical failures with reasoning.
    for i in range(2):
        results = await _step(toolset, tool, i)
        toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 2

    # Same call args, different error signature -> progress: count restarts at 1.
    tool.message = "boom: a different failure"
    results = await _step(toolset, tool, 2)
    toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 1
    assert not toolset.force_stop_turn
    # The normal repeat ladders were reset by this reasoned progress step.
    assert toolset._turn_call_history == []


@pytest.mark.asyncio
async def test_success_with_reasoning_resets_failure_ladder() -> None:
    toolset = KimiToolset()
    tool = _MutableTool()
    toolset.add(tool)

    for i in range(2):
        results = await _step(toolset, tool, i)
        toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 2

    tool.should_fail = False
    results = await _step(toolset, tool, 2)
    toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 0
    assert toolset._failure_signature_state is None
    assert toolset._turn_call_history == []
    assert not toolset.force_stop_turn

    # After progress, a fresh identical failure starts counting at 1 again.
    tool.should_fail = True
    results = await _step(toolset, tool, 3)
    toolset.record_step_outcomes(results, has_reasoning=True)
    assert toolset._failure_signature_count == 1
    assert not toolset.force_stop_turn


@pytest.mark.asyncio
async def test_identical_failure_without_reasoning_also_stops_at_five() -> None:
    toolset = KimiToolset()
    tool = _MutableTool()
    toolset.add(tool)

    for i in range(4):
        results = await _step(toolset, tool, i)
        toolset.record_step_outcomes(results, has_reasoning=False)
    assert toolset._failure_signature_count == 4
    assert not toolset.force_stop_turn

    results = await _step(toolset, tool, 4)
    toolset.record_step_outcomes(results, has_reasoning=False)
    assert toolset._failure_signature_count == 5
    assert toolset.force_stop_turn
    assert toolset.force_stop_reason == "identical-failure"
