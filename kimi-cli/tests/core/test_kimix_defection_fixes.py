"""Regression tests for the Kimix defection fixes (kimix_defection.md).

Covers the client-side items of the report (2026-12-24 run):

* K-1 — the convergence gate only converges after an edit (a pre-edit baseline
  run never arms it), exploration ``python - <<PY`` probes are not
  verification, and an identical repeat after a clean pass stops at once;
* K-2 — worker prompt: edit through ``edit``/``write`` (no silent bash string
  replace), and verify the acceptance examples the prompt states;
* K-3 / K-8 — convergence tightening (identical-repeat stop);
* K-4 — task-scoped budget baseline in non-interactive runs, and the prompt
  loop never retries a budget hard stop;
* K-5 / K-6 / K-7 — worker cost defaults (prune/compact ceilings, 600K task
  budget, adaptive reasoning effort), slim tool surface, bash pre-flight and
  prompt guidance (Maven offline template, concise final answer).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest

from kimi_cli.soul.agent import Runtime, load_agent
from kimi_cli.soul.context_budget import compaction_threshold
from kimi_cli.soul.convergence_gate import (
    REDUNDANT_VERIFICATION_DIRECTIVE,
    ConvergenceGate,
    redundant_directive,
)
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import ToolError, ToolOk, ToolResult

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER_MANIFEST = REPO_ROOT / "src" / "kimix" / "agent_worker.json"


# ── helpers ──────────────────────────────────────────────────────────────────


def _call(call_id: str, name: str, args: dict[str, Any]) -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(name=name, arguments=orjson.dumps(args).decode()),
    )


def _assistant(*calls: ToolCall) -> Message:
    return Message(role="assistant", content=[TextPart(text="")], tool_calls=list(calls))


def _result(call_id: str, output: str, *, error: bool = False) -> ToolResult:
    return_value = (
        ToolError(output=output, message="failed", brief="failed")
        if error
        else ToolOk(output=output, message="success", brief="ok")
    )
    return ToolResult(tool_call_id=call_id, return_value=return_value)


def _output_text(result: ToolResult) -> str:
    output = result.return_value.output
    if isinstance(output, str):
        return output
    return "\n".join(str(getattr(part, "text", "")) for part in output)


# ── worker tool surface (previous round) ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_worker_initial_tool_surface_is_slim(runtime: Runtime) -> None:
    import sys

    agent = await load_agent(WORKER_MANIFEST, runtime, mcp_configs=[])
    toolset = agent.toolset
    tools = toolset.sorted_tools
    names = {tool.name for tool in tools}
    # Cold tools are deferred: the report measured 5 calls out of 351 across
    # pair with the first-class shells, and subagent delegation is a primary
    # worker action — all three stay first class.
    demoted = {"skill", "compact", "fetch_url"}
    assert demoted.isdisjoint(names), f"second-class tools leaked: {demoted & names}"
    assert demoted <= set(toolset.second_class_tools)
    # Core coding tools stay first class.
    primary_shell = "pwsh" if sys.platform == "win32" else "bash"
    for core in (
        "read", "edit", "write", "grep", primary_shell, "tool_search",
        "job_output", "python", "subagent", "todo_list",
    ):
        assert core in names, f"missing first-class core tool: {core}"
    assert "job_output" not in toolset.second_class_tools
    assert "python" not in toolset.second_class_tools
    assert "subagent" not in toolset.second_class_tools
    assert "todo_list" not in toolset.second_class_tools
    assert not toolset.is_deferred("subagent")
    assert not toolset.is_deferred("todo_list")
    if sys.platform == "win32":
        assert "bash" not in names
        assert "pwsh" not in toolset.second_class_tools
    assert len({name for name in names if name not in ("pwsh", "bash")}) <= 10
    total_chars = len(orjson.dumps([tool.model_dump() for tool in tools]))
    # PR-E S-A slim shell schemas/descriptions bring the worker toolset down to
    # ~14.8k chars; keep the tightened 16,000 char budget.
    assert total_chars <= 16_000, f"initial tool schema too large: {total_chars} chars"


def test_tool_search_description_names_every_second_class_tool() -> None:
    from kimi_cli.tools.tool_search import build_tool_search_description

    second_class = [
        "apply_patch",
        "broadcast",
        "browser_use",
        "code_intel",
        "compact",
        "computer_use",
        "fetch_url",
        "list_agents",
        "memory",
        "pwsh",
        "read_image",
        "recall",
        "research",
        "skill",
        "todo_list",
        "web_search",
    ]
    desc = build_tool_search_description(second_class)
    for name in second_class:
        assert f"`{name}`" in desc, f"deferred tool {name} is not discoverable by name"
    assert len(desc) < 700, f"tool_search description too long: {len(desc)}"


def test_low_value_params_are_hidden_but_still_accepted() -> None:
    from kimi_cli.tools.file.edit.params import EditParams
    from kimi_cli.tools.file.grep_local import Params as GrepParams
    from kimi_cli.tools.file.read import Params as ReadParams
    from kimi_cli.tools.file.write import Params as WriteParams
    from kimi_cli.tools.tool_search import ToolSearchParams

    cases = [
        (ReadParams, {"file_path": "a.py", "force_reread": True, "sql_query": "select 1"}, ["force_reread", "sql_query", "pdf_page", "connect"]),
        (GrepParams, {"pattern": "x", "deduplicate_output": False, "include_ignored": True}, ["deduplicate_output", "include_ignored", "multiline", "record"]),
        (WriteParams, {"file_path": "a.py", "content": "x", "mkdir": False}, ["mkdir", "allow_auto_generated", "connect", "patch_id"]),
        (EditParams, {"file_path": "a.py", "old_string": "a", "new_string": "b", "patch_id": "p1"}, ["patch_id", "allow_conflicts", "connect", "expected_sha256"]),
        (ToolSearchParams, {"query": "x", "page": 2}, ["page", "page_size", "server"]),
    ]
    for model, payload, hidden in cases:
        props = model.model_json_schema().get("properties", {})
        for name in hidden:
            assert name not in props, f"{model.__name__}.{name} still advertised"
        # still accepted (and validated) by the params model
        parsed = model.model_validate(payload)
        assert parsed is not None


# ── K-2 / K-3 / K-6: context ceilings + worker cost defaults ─────────────────────────────────────


def test_compaction_threshold_honors_absolute_ceiling() -> None:
    percentage_only = compaction_threshold(
        128_000,
        trigger_ratio=0.8,
        reserved_context_size=75_000,
        max_tokens=16_384,
    )
    assert percentage_only > 60_000, "percentage trigger should be far away on a 128K window"
    capped = compaction_threshold(
        128_000,
        trigger_ratio=0.8,
        reserved_context_size=75_000,
        max_tokens=16_384,
        soft_token_threshold=30_000,
    )
    assert capped == 30_000
    # A ceiling above the percentage trigger never raises the threshold.
    higher = compaction_threshold(
        128_000,
        trigger_ratio=0.8,
        reserved_context_size=75_000,
        max_tokens=16_384,
        soft_token_threshold=1_000_000,
    )
    assert higher == percentage_only


def test_loop_control_exposes_worker_cost_knobs() -> None:
    from kimi_cli.config import Config

    lc = Config().loop_control
    assert lc.compaction_soft_token_threshold == 0  # opt-in, percentage trigger by default
    assert lc.convergence_gate_enabled is False
    assert lc.convergence_gate_max_redundant_verifications == 2


def test_non_interactive_applies_worker_cost_defaults() -> None:
    from kimix.utils.config import (
        _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
        _WORKER_COST_DEFAULTS,
        _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD,
        _WORKER_TASK_TOKEN_BUDGET,
        _apply_worker_cost_defaults,
    )

    from kimi_cli.config import LoopControl

    assert _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD == 24_000
    assert _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD == 50_000

    lc = LoopControl(non_interactive=True)
    _apply_worker_cost_defaults(lc, {})
    assert lc.prune_soft_token_threshold == _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD == 24_000
    assert lc.compaction_soft_token_threshold == _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD == 50_000
    assert lc.async_compaction_enabled is False
    assert lc.tool_output_max_bytes == 32_768
    assert lc.deferred_catalog_extensions_only is True
    assert lc.skill_catalog_include_builtin is False
    assert lc.convergence_gate_enabled is True
    # Never early stop a normal run: the worker defaults must NOT pin a task
    # budget (a budget hard-stops the turn while the provider is still fine).
    assert "task_token_budget" not in _WORKER_COST_DEFAULTS
    assert lc.task_token_budget is None
    assert _WORKER_TASK_TOKEN_BUDGET > 610_806  # legacy reference value only
    # A pipe doesn't opt into changing the provider's reasoning effort.
    assert lc.adaptive_reasoning_enabled is False

    # Explicit config values win (including explicit 0 and False overrides).
    pinned = LoopControl(
        non_interactive=True,
        task_token_budget=42_000,
        compaction_soft_token_threshold=12_000,
        prune_soft_token_threshold=0,
        tool_output_max_bytes=0,
        convergence_gate_enabled=False,
        deferred_catalog_extensions_only=False,
        skill_catalog_include_builtin=True,
    )
    _apply_worker_cost_defaults(
        pinned,
        {
            "task_token_budget": 42_000,
            "compaction_soft_token_threshold": 12_000,
            "prune_soft_token_threshold": 0,
            "tool_output_max_bytes": 0,
            "convergence_gate_enabled": False,
            "deferred_catalog_extensions_only": False,
            "skill_catalog_include_builtin": True,
        },
    )
    assert pinned.task_token_budget == 42_000
    assert pinned.compaction_soft_token_threshold == 12_000
    assert pinned.prune_soft_token_threshold == 0
    assert pinned.tool_output_max_bytes == 0
    assert pinned.convergence_gate_enabled is False
    assert pinned.deferred_catalog_extensions_only is False
    assert pinned.skill_catalog_include_builtin is True

    # Explicit 0 soft thresholds also win on a fresh worker config.
    zeroed = LoopControl(
        non_interactive=True,
        compaction_soft_token_threshold=0,
        prune_soft_token_threshold=0,
    )
    _apply_worker_cost_defaults(
        zeroed,
        {"compaction_soft_token_threshold": 0, "prune_soft_token_threshold": 0},
    )
    assert zeroed.compaction_soft_token_threshold == 0
    assert zeroed.prune_soft_token_threshold == 0

    # Interactive runs keep the library defaults.
    interactive = LoopControl()
    _apply_worker_cost_defaults(interactive, {})
    assert interactive.task_token_budget is None
    assert interactive.compaction_soft_token_threshold == 0
    assert interactive.prune_soft_token_threshold == 48_000
    assert interactive.convergence_gate_enabled is False
    assert interactive.deferred_catalog_extensions_only is False
    assert interactive.skill_catalog_include_builtin is True
    assert interactive.tool_output_max_bytes == 0
    assert interactive.async_compaction_enabled is True
    assert interactive.adaptive_reasoning_enabled is False


def test_apply_cli_env_overrides_populates_worker_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """The non-interactive entrypoint path applies the worker cost defaults."""
    import kimix.base as base
    from kimix.utils.config import _apply_cli_env_overrides

    from kimi_cli.config import Config

    monkeypatch.setattr(base, "_default_non_interactive", True)
    cfg = Config()
    _apply_cli_env_overrides(
        cfg, {"model": "ds_flash", "type": "openai_legacy", "url": "http://127.0.0.1:1"}
    )
    lc = cfg.loop_control
    assert lc.non_interactive is True
    assert lc.prune_soft_token_threshold == 24_000
    assert lc.compaction_soft_token_threshold == 50_000
    # Unlimited task budget: the model quits the session, not a hard stop.
    assert lc.task_token_budget is None
    assert lc.adaptive_reasoning_enabled is False
    assert lc.async_compaction_enabled is False
    assert lc.tool_output_max_bytes == 32_768
    assert lc.deferred_catalog_extensions_only is True
    assert lc.skill_catalog_include_builtin is False
    assert lc.convergence_gate_enabled is True

    assert lc.adaptive_reasoning_max_effort == "high"
    assert lc.exploration_nudge_steps == 0

    # Explicit loop_control keys in the provider config win (including 0/False).
    from kimi_cli.config import LoopControl

    cfg_explicit = Config()
    cfg_explicit.loop_control = LoopControl(
        non_interactive=True,
        compaction_soft_token_threshold=0,
        prune_soft_token_threshold=0,
        tool_output_max_bytes=65_536,
        convergence_gate_enabled=False,
        deferred_catalog_extensions_only=False,
        skill_catalog_include_builtin=True,
    )
    _apply_cli_env_overrides(
        cfg_explicit,
        {
            "model": "ds_flash",
            "type": "openai_legacy",
            "url": "http://127.0.0.1:1",
            "loop_control": {
                "compaction_soft_token_threshold": 0,
                "prune_soft_token_threshold": 0,
                "tool_output_max_bytes": 65_536,
                "convergence_gate_enabled": False,
                "deferred_catalog_extensions_only": False,
                "skill_catalog_include_builtin": True,
            },
        },
    )
    lc_explicit = cfg_explicit.loop_control
    assert lc_explicit.non_interactive is True
    assert lc_explicit.compaction_soft_token_threshold == 0
    assert lc_explicit.prune_soft_token_threshold == 0
    assert lc_explicit.tool_output_max_bytes == 65_536
    assert lc_explicit.convergence_gate_enabled is False
    assert lc_explicit.deferred_catalog_extensions_only is False
    assert lc_explicit.skill_catalog_include_builtin is True

    # An explicit env choice still wins over the worker default.
    monkeypatch.setattr(base, "_default_non_interactive", True)
    monkeypatch.setenv("KIMIX_ADAPTIVE_REASONING", "0")
    cfg3 = Config()
    _apply_cli_env_overrides(
        cfg3, {"model": "ds_flash", "type": "openai_legacy", "url": "http://127.0.0.1:1"}
    )
    assert cfg3.loop_control.adaptive_reasoning_enabled is False
    assert cfg3.loop_control.task_token_budget is None
    monkeypatch.delenv("KIMIX_ADAPTIVE_REASONING", raising=False)

    # Interactive stays untouched.
    monkeypatch.setattr(base, "_default_non_interactive", False)
    cfg2 = Config()
    _apply_cli_env_overrides(
        cfg2, {"model": "ds_flash", "type": "openai_legacy", "url": "http://127.0.0.1:1"}
    )
    assert cfg2.loop_control.non_interactive is False
    assert cfg2.loop_control.compaction_soft_token_threshold == 0
    assert cfg2.loop_control.prune_soft_token_threshold == 48_000
    assert cfg2.loop_control.convergence_gate_enabled is False
    assert cfg2.loop_control.deferred_catalog_extensions_only is False
    assert cfg2.loop_control.skill_catalog_include_builtin is True
    assert cfg2.loop_control.tool_output_max_bytes == 0
    assert cfg2.loop_control.task_token_budget is None


# ── K-1 / K-3: convergence gate ──────────────────────────────────────────────


def _edit_step(gate: ConvergenceGate, step_no: int = 0) -> None:
    """Record a successful edit so the gate is armed (K-1)."""
    gate.observe_step(
        _assistant(_call(f"e{step_no}", "edit", {"file_path": "solution.py", "old_string": "a", "new_string": "b"})),
        [_result(f"e{step_no}", "edited")],
        step_no=step_no,
    )


class TestConvergenceGate:
    def test_redundant_verification_gets_directive_and_force_stops(self) -> None:
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        _edit_step(gate, 0)
        out1 = gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "python -m pytest solution.py"})),
            [_result("c1", "exit_code: 0\n1 passed")],
            step_no=1,
        )
        assert not out1.redundant and not out1.force_stop
        assert gate.is_clean and gate.clean_command == "python -m pytest solution.py"

        results2 = [_result("c2", "exit_code: 0\n1 passed")]
        out2 = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": "python -m pytest solution.py -q"})),
            results2,
            step_no=2,
        )
        assert out2.redundant and not out2.force_stop
        assert out2.redundant_streak == 1
        assert REDUNDANT_VERIFICATION_DIRECTIVE in _output_text(results2[0])

        results3 = [_result("c3", "exit_code: 0\n1 passed")]
        out3 = gate.observe_step(
            _assistant(_call("c3", "bash", {"cmd": "python -m pytest solution.py"})),
            results3,
            step_no=3,
        )
        assert out3.redundant and out3.force_stop
        assert REDUNDANT_VERIFICATION_DIRECTIVE in _output_text(results3[0])

    def test_baseline_verification_before_any_edit_never_arms_the_gate(self) -> None:
        """K-1 (T03): a pre-edit test run is not convergence evidence."""
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        results1 = [_result("c1", "exit_code: 0\n1 passed")]
        out1 = gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "python -m pytest tests"})),
            results1,
            step_no=1,
        )
        assert not out1.redundant and not out1.force_stop
        assert not gate.is_clean and not gate.has_edited
        assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(results1[0])

        # Repeating the baseline check is still not "convergence": no directive,
        # no force-stop, no clean state.
        results2 = [_result("c2", "exit_code: 0\n1 passed")]
        out2 = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": "python -m pytest tests"})),
            results2,
            step_no=2,
        )
        assert not out2.redundant and not out2.force_stop
        assert not gate.is_clean
        assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(results2[0])

    def test_exploration_probe_is_not_a_verification(self) -> None:
        """K-1 (T03): a `python - <<'PY'` probe is exploration, not verification."""
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        _edit_step(gate, 0)
        probe = (
            "cd repo && python - <<'PY'\n"
            "# test ConditionSet substitution\n"
            "from sympy import *\n"
            "print(1)\n"
            "PY"
        )
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "python -m pytest -q"})),
            [_result("c1", "exit_code: 0\n1 passed")],
            step_no=1,
        )
        assert gate.is_clean
        results = [_result("c2", "exit_code: 0\n1")]
        out = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": probe})),
            results,
            step_no=2,
            changed_files=["solution.py"],
        )
        assert not out.redundant and not out.force_stop
        assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(results[0])

    def test_identical_repeat_after_clean_pass_stops(self) -> None:
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        _edit_step(gate, 0)
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "pytest -q tests/test_a.py"})),
            [_result("c1", "exit_code: 0")],
            step_no=1,
        )
        assert gate.is_clean
        # The exact same clean command with no edit in between is pure waste:
        # stop at once instead of tolerating max_redundant more repetitions.
        out = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": "pytest  -q   tests/test_a.py"})),
            [_result("c2", "exit_code: 0")],
            step_no=2,
        )
        assert out.redundant and out.force_stop

    def test_edit_clears_the_clean_state(self) -> None:
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        _edit_step(gate, 0)
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "pytest -q"})),
            [_result("c1", "exit_code: 0")],
            step_no=1,
        )
        assert gate.is_clean
        out = gate.observe_step(
            _assistant(_call("c2", "edit", {"file_path": "solution.py", "old_string": "a", "new_string": "b"})),
            [_result("c2", "edited")],
            step_no=2,
        )
        assert not out.redundant and not gate.is_clean and gate.redundant_streak == 0
        # The verification after the edit is a fresh pass, not a repeat.
        out = gate.observe_step(
            _assistant(_call("c3", "bash", {"cmd": "pytest -q"})),
            [_result("c3", "exit_code: 0")],
            step_no=3,
        )
        assert not out.redundant and gate.is_clean

    def test_failing_verification_clears_clean_state(self) -> None:
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        _edit_step(gate, 0)
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "pytest -q"})),
            [_result("c1", "exit_code: 0")],
            step_no=1,
        )
        out = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": "pytest -q"})),
            [_result("c2", "exit_code: 1\n1 failed", error=True)],
            step_no=2,
        )
        assert not out.redundant and not gate.is_clean

    def test_non_verification_commands_do_not_mark_clean(self) -> None:
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        _edit_step(gate, 0)
        out = gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "ls src"})),
            [_result("c1", "a.py")],
            step_no=1,
        )
        assert not out.redundant and not gate.is_clean

    def test_python_verification_uses_edited_paths(self) -> None:
        gate = ConvergenceGate(enabled=True, max_redundant=2)
        # `changed_files` only classifies the python snippet; the gate is armed
        # by an edit observed in this turn (never by the session-scoped store).
        _edit_step(gate, 0)
        out = gate.observe_step(
            _assistant(_call("c1", "python", {"code": "import solution"})),
            [_result("c1", "ok")],
            step_no=1,
            changed_files=["solution.py"],
        )
        assert gate.is_clean and out.clean_command == "import solution"

    def test_disabled_gate_is_a_noop(self) -> None:
        gate = ConvergenceGate(enabled=False)
        results = [_result("c1", "exit_code: 0")]
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "pytest -q"})), results, step_no=1
        )
        assert not gate.is_clean
        results2 = [_result("c2", "exit_code: 0")]
        out = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": "pytest -q"})), results2, step_no=2
        )
        assert not out.redundant and not out.force_stop
        assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(results2[0])

    def test_from_loop_control_reads_the_config(self) -> None:
        cfg = SimpleNamespace(
            convergence_gate_enabled=True,
            convergence_gate_max_redundant_verifications=1,
        )
        gate = ConvergenceGate.from_loop_control(cfg)
        assert gate.enabled
        _edit_step(gate, 0)
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "pytest -q"})),
            [_result("c1", "exit_code: 0")],
            step_no=1,
        )
        out = gate.observe_step(
            _assistant(_call("c2", "bash", {"cmd": "pytest -q"})),
            [_result("c2", "exit_code: 0")],
            step_no=2,
        )
        assert out.force_stop, "max_redundant=1 should stop on the first repeat"

    def test_reset_clears_state_at_turn_boundary(self) -> None:
        gate = ConvergenceGate()
        _edit_step(gate, 0)
        gate.observe_step(
            _assistant(_call("c1", "bash", {"cmd": "pytest -q"})),
            [_result("c1", "exit_code: 0")],
            step_no=1,
        )
        assert gate.is_clean and gate.has_edited
        gate.reset()
        assert not gate.is_clean and not gate.has_edited and gate.clean_command == ""

    def test_directive_mentions_the_clean_command(self) -> None:
        text = redundant_directive("python -m pytest solution.py")
        assert REDUNDANT_VERIFICATION_DIRECTIVE in text
        assert "python -m pytest solution.py" in text
        assert "text-only" in text


def test_soul_observe_convergence_wires_gate_into_the_step() -> None:
    """`KimiSoul._observe_convergence` annotates results in place."""
    from kimi_cli.soul.kimisoul import KimiSoul

    soul = SimpleNamespace(
        _convergence_gate=ConvergenceGate(enabled=True, max_redundant=2),
        _configured_verification_commands=lambda: [],
        _working_state_store=None,
        _working_state_edit_paths=lambda name, args: [args.get("file_path", "")],
        _current_step_no=1,
    )
    edited = [_result("c0", "edited solution.py")]
    assert KimiSoul._observe_convergence(
        soul,
        edited,
        _assistant(_call("c0", "edit", {"file_path": "solution.py", "old_string": "a", "new_string": "b"})),
    ) is False
    first = [_result("c1", "exit_code: 0")]
    assert KimiSoul._observe_convergence(
        soul, first, _assistant(_call("c1", "bash", {"cmd": "pytest tests"}))
    ) is False
    assert REDUNDANT_VERIFICATION_DIRECTIVE not in _output_text(first[0])
    # Repeating the exact clean command means convergence is established.
    second = [_result("c2", "exit_code: 0")]
    assert KimiSoul._observe_convergence(
        soul, second, _assistant(_call("c2", "bash", {"cmd": "pytest tests"}))
    ) is True
    assert REDUNDANT_VERIFICATION_DIRECTIVE in _output_text(second[0])


# ── K-1: verification classifier (inline heredoc probes) ────────────────────


class TestInlineVerificationClassifier:
    def test_python_heredoc_probe_is_not_a_verification(self) -> None:
        from kimi_cli.soul.verification_classifier import is_shell_verification_command

        probe = (
            "cd repo && python - <<'PY'\n"
            "from sympy import *\n"
            "# test ConditionSet base substitution\n"
            "print('c.subs y->1/3:', c.subs(y, S.One/3))\n"
            "PY"
        )
        assert is_shell_verification_command(probe) is False
        # Inline code with real assertion evidence stays a verification.
        assert is_shell_verification_command("python - <<'PY'\nassert 1 == 1\nPY") is True
        assert is_shell_verification_command("python -c 'import pytest; pytest.main()'") is True
        assert is_shell_verification_command("python -c 'print(1)'") is False

    def test_real_runner_commands_stay_verification(self) -> None:
        from kimi_cli.soul.verification_classifier import is_shell_verification_command

        assert is_shell_verification_command("python -m pytest -q tests") is True
        # `bin/test -C` is sympy's test runner: `-C` must not be read as
        # python's `-c` inline flag.
        assert is_shell_verification_command("python bin/test -C --verbose sympy/sets/tests/test_conditionset.py") is True
        assert is_shell_verification_command("grep -n test src/a.py") is False


# ── K-4: task-scoped budget baseline (non-interactive) ──────────────────────


def _usage(input_other: int, output: int = 0) -> Any:
    from kosong.chat_provider import TokenUsage

    return TokenUsage(
        input_other=input_other,
        output=output,
        input_cache_read=0,
        input_cache_creation=0,
    )


def _budget_loop_control(non_interactive: bool) -> Any:
    return SimpleNamespace(
        task_token_budget=1000,
        budget_soft_warning_ratio=0.8,
        budget_hard_stop_enabled=True,
        non_interactive=non_interactive,
    )


def test_task_scoped_budget_survives_a_new_turn_in_worker_mode(tmp_path: Path) -> None:
    from kimi_cli.soul.budget_guard import BudgetGuard
    from kimi_cli.soul.token_ledger import TaskTokenLedger

    ledger = TaskTokenLedger.restore(tmp_path / "ledger.jsonl", root_session_id="r")
    guard = BudgetGuard(ledger, _budget_loop_control(True))
    guard.begin_turn("t1")
    ledger.record_usage(_usage(800), call_kind="main", model="m", turn_id="t1")
    assert guard.check("t1").kind == "soft"

    # A hard stop ends the turn; the worker layer then starts another turn in
    # the same session.  The baseline must NOT be re-based: the new turn starts
    # from the same task cumulative spend and is immediately over budget.
    guard.begin_turn("t2")
    assert guard.check("t2").status.tokens_used == 800
    ledger.record_usage(_usage(300), call_kind="main", model="m", turn_id="t2")
    # First crossing of the hard limit in a non-interactive run grants the
    # one-shot wrap-up window instead of truncating the run mid-repair.
    wrap_up = guard.check("t2")
    assert wrap_up.kind == "wrap_up"
    assert wrap_up.status.tokens_used == 1100
    # A second crossing (beyond 1 + grace) hard-stops the run.
    ledger.record_usage(_usage(300), call_kind="main", model="m", turn_id="t2")
    hard = guard.check("t2")
    assert hard.kind == "hard"
    assert hard.status.tokens_used == 1400

    # An explicit reset (/budget) is the only way to re-base.
    guard.reset_turn("t2")
    assert guard.check("t2").status.tokens_used == 0


def test_interactive_budget_still_re_baselines_each_turn(tmp_path: Path) -> None:
    from kimi_cli.soul.budget_guard import BudgetGuard
    from kimi_cli.soul.token_ledger import TaskTokenLedger

    ledger = TaskTokenLedger.restore(tmp_path / "ledger.jsonl", root_session_id="r")
    guard = BudgetGuard(ledger, _budget_loop_control(False))
    guard.begin_turn("t1")
    ledger.record_usage(_usage(800), call_kind="main", model="m", turn_id="t1")
    assert guard.check("t1").kind == "soft"
    guard.begin_turn("t2")
    assert guard.check("t2").status.tokens_used == 0


def test_budget_guard_todo_to_dict_omits_notes() -> None:
    from kimi_cli.session_state import TodoItemState
    from kimi_cli.soul.budget_guard import _todo_to_dict

    parent = TodoItemState(
        title="Parent",
        status="in_progress",
        children=[TodoItemState(title="Child", status="pending")],
    )
    assert _todo_to_dict(parent) == {
        "title": "Parent",
        "status": "in_progress",
        "children": [{"title": "Child", "status": "pending"}],
    }
    assert "notes" not in _todo_to_dict(
        SimpleNamespace(title="Legacy", status="pending", notes="ignored", children=[])
    )


def test_prompt_loop_does_not_retry_the_budget_hard_stop() -> None:
    """K-4: BudgetExceededError is terminal — the prompt loop must not resend."""
    import inspect

    from kimix.utils import prompting

    source = inspect.getsource(prompting._run_prompt_attempts)
    assert "except BudgetExceededError:" in source
    # The hard stop is terminal: no retry, no failover to a backup account.
    assert "BudgetExceededError" in inspect.getsource(prompting._run_single_prompt)


# ── K-7: bash pre-flight + suggestions ───────────────────────────────────────


class TestBashPreflight:
    def test_cd_into_missing_directory_is_rejected_with_suggestion(self, tmp_path: Path) -> None:
        from kimi_cli.tools.file.bash.preflight import preflight_error

        (tmp_path / "solution.py").write_text("x = 1\n")
        error = preflight_error("cd soultion.py && ls", tmp_path)
        assert error is not None
        assert "cd soultion.py" in error
        assert "solution.py" in error  # nearest existing candidate

    def test_cd_into_existing_directory_passes(self, tmp_path: Path) -> None:
        from kimi_cli.tools.file.bash.preflight import preflight_error

        (tmp_path / "pkg").mkdir()
        assert preflight_error("cd pkg && ls", tmp_path) is None
        assert preflight_error("pkg", tmp_path) is None

    def test_cd_failure_only_rejects_and_chain(self, tmp_path: Path) -> None:
        from kimi_cli.tools.file.bash.preflight import preflight_error

        assert preflight_error("cd missing && ls", tmp_path) is not None
        # `||` / `;` continue without the directory: the shell decides.
        assert preflight_error("cd missing || echo fallback", tmp_path) is None
        assert preflight_error("cd missing; ls", tmp_path) is None

    def test_cat_of_missing_file_is_rejected_with_suggestion(self, tmp_path: Path) -> None:
        from kimi_cli.tools.file.bash.preflight import preflight_error

        (tmp_path / "solution.py").write_text("x = 1\n")
        error = preflight_error("cat solution.p", tmp_path)
        assert error is not None
        assert "solution.py" in error
        assert preflight_error("cat solution.py", tmp_path) is None
        # Flag values are not path operands.
        assert preflight_error("head -n 20 solution.py", tmp_path) is None
        assert preflight_error("head -n 20 missing.py", tmp_path) is not None
        assert preflight_error("cat -- solution.py", tmp_path) is None

    def test_shell_syntax_is_left_to_the_shell(self, tmp_path: Path) -> None:
        from kimi_cli.tools.file.bash.preflight import preflight_error

        assert preflight_error("cat $FILE", tmp_path) is None
        assert preflight_error("cat missing*.py", tmp_path) is None
        assert preflight_error("cat missing.py > out.txt", tmp_path) is None
        assert preflight_error("cat missing.py | head", tmp_path) is None
        assert preflight_error("echo hi", tmp_path) is None
        assert preflight_error("cd ~", tmp_path) is None

    def test_suggest_failure_hint_parses_shell_output(self, tmp_path: Path) -> None:
        from kimi_cli.tools.file.bash.preflight import suggest_failure_hint

        (tmp_path / "solution.py").write_text("x = 1\n")
        hint = suggest_failure_hint(
            "cat: solution.p: No such file or directory", "cat solution.p", tmp_path
        )
        assert hint is not None and "solution.py" in hint
        assert suggest_failure_hint("exit_code: 2", "pytest", tmp_path) is None

    @pytest.mark.asyncio
    async def test_bash_tool_rejects_missing_cd_before_spawn(
        self, session: Any, tmp_path: Path
    ) -> None:
        from kimi_cli.tools import SkipThisTool
        from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams, find_bash

        if find_bash() is None:
            pytest.skip("bash not available")
        try:
            tool = Bash(session)
        except SkipThisTool:
            pytest.skip("bash tool disabled")
        missing = tmp_path / "no-such-dir"
        result = await tool(BashParams(cmd=f"cd {missing.as_posix()} && echo hi"))
        assert isinstance(result, ToolError)
        assert "does not exist" in result.message


# ── K-2 / K-6 / K-7: worker prompt guidance ────────────────────────────


def test_worker_prompt_carries_defection_guidance() -> None:
    from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

    prompt_fn = get_system_prompt(yolo=True, work_dir="C:/ws", agent_role=SystemPromptType.Worker)
    prompt = prompt_fn(
        SimpleNamespace(
            config=SimpleNamespace(
                loop_control=SimpleNamespace(
                    worker_guidance_enabled=True,
                    tool_guidance_enabled=False,
                )
            ),
            builtin_args=SimpleNamespace(KIMI_OS="Windows", KIMI_WORK_DIR="C:/ws", KIMI_SKILLS="")
        )
    )
    # K-2: convergence — stop once the targeted test passes.
    assert "Once a targeted test passes after your last edit, stop" in prompt
    # K-1: stateful class contract + repeated-call self-test.
    assert "Stateful classes: consume or reset state per call" in prompt
    # K-5 / K-7: explore with grep, narrow reads, parallel tool calls.
    assert "Grep the symbol or test name first, then read a narrow span" in prompt
    assert "batch shell steps" not in prompt
    # K-2 (T27): edits go through edit/write; scripted replaces must assert.
    # PR-E: Windows default shell is pwsh, so default guidance names pwsh.
    assert "Edit files with `edit`/`write`, never a silent string replace in pwsh" in prompt
    # K-2 (T27): verify the prompt's acceptance examples, not just repo tests.
    assert "run the acceptance examples the prompt states" in prompt
    # K-6: concise final answer.
    assert "Final answer: what changed + how it was verified" in prompt
    # K-7: offline Maven template.
    assert "mvn -o -q" in prompt
    # Deferred tools are discoverable through tool_search.
    assert "Deferred tools" in prompt and "tool_search(exact_name=...)" in prompt
    assert "# Tool guidance" not in prompt
    assert "one action per turn" not in prompt
    # The prompt stays compact (the tool schemas carry the bulk of the budget).
    assert len(prompt) < 2_500

    # Explicit bash preference still renders bash guidance (POSIX / opt-in).
    bash_prompt = get_system_prompt(yolo=True, work_dir="C:/ws", agent_role=SystemPromptType.Worker)(
        SimpleNamespace(
            config=SimpleNamespace(
                loop_control=SimpleNamespace(
                    worker_guidance_enabled=True,
                    tool_guidance_enabled=False,
                )
            ),
            builtin_args=SimpleNamespace(
                KIMI_OS="Windows", KIMI_WORK_DIR="C:/ws", KIMI_SKILLS="", KIMI_SHELL="bash"
            ),
        )
    )
    assert "Edit files with `edit`/`write`, never a silent string replace in bash" in bash_prompt


def test_worker_prompt_with_tool_guidance_budget() -> None:
    from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

    def render(wg: bool, tg: bool, shell: str | None = None) -> str:
        builtin_kwargs = {"KIMI_OS": "Windows", "KIMI_WORK_DIR": "C:/ws", "KIMI_SKILLS": ""}
        if shell is not None:
            builtin_kwargs["KIMI_SHELL"] = shell
        prompt_fn = get_system_prompt(yolo=True, work_dir="C:/ws", agent_role=SystemPromptType.Worker)
        return prompt_fn(
            SimpleNamespace(
                config=SimpleNamespace(
                    loop_control=SimpleNamespace(
                        worker_guidance_enabled=wg,
                        tool_guidance_enabled=tg,
                    )
                ),
                builtin_args=SimpleNamespace(**builtin_kwargs),
            )
        )

    full = render(True, True)
    assert "# Tool guidance" in full
    assert "Run independent tool calls in one turn for parallel execution" in full
    assert "Deferred tools" in full and "tool_search(exact_name=...)" in full
    # Deduplicated against sp_worker_core and sp_worker_tools.
    assert "Parallel tool calls." not in full
    assert full.count("tool_search(exact_name=...)") == 1
    assert "one action per turn" not in full
    assert "batch shell steps" not in full
    assert "Persist until done; finish the turn only when the task is complete." in full
    assert "mvn -o -q" in full
    # Volatile environment block sits at the very end.
    assert full.endswith("</env>")
    assert full.rfind("<env>") > full.index("# Tool guidance")
    assert len(full) < 4_000

    # Explicit bash shell renders bash guidance.
    bash_prompt = render(True, True, shell="bash")
    assert "`bash` takes `command`" in bash_prompt

    # Pure Tool guidance ablation arm (worker_guidance off, tool_guidance on).
    pure_tg = render(False, True)
    assert "# Tool guidance" in pure_tg
    assert "Persist until done" not in pure_tg
    assert "Verify with tests" not in pure_tg
    assert "Don't repeat yourself." not in pure_tg
    assert len(pure_tg) < 2_000

    # pwsh-first shell parameterizes both sp_worker_core and Tool guidance.
    pwsh_prompt = render(True, True, shell="pwsh")
    assert "Use `pwsh`/`python` for long commands" in pwsh_prompt
    assert "never a silent string replace in pwsh" in pwsh_prompt
    assert "`cmd /c mvn.cmd ...`" in pwsh_prompt
    assert "`pwsh` takes `command` (PowerShell:" in pwsh_prompt


# ── Regression: the convergence gate must never quit a tool-calling step ──────


@pytest.mark.asyncio
async def test_convergence_gate_does_not_end_turn_on_tool_call(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A redundant verification must NOT end the turn before the model replies.

    The gate runs right after tool execution, so its assistant message carries
    only a tool call (here the second ``pytest``) and no text block — the
    provider never signaled completion.  Terminating the turn there produced a
    blank ``Finished, context usage: ...`` right after ``✓ bash``.  The gate
    may only append its directive; the model must get its next step and finish
    with a normal text response.
    """
    from collections.abc import AsyncIterator

    from pydantic import BaseModel

    import kimi_cli.soul.kimisoul as kimisoul_module
    from kimi_cli.llm import LLM
    from kimi_cli.soul.agent import Agent
    from kimi_cli.soul.context import Context
    from kimi_cli.soul.kimisoul import KimiSoul
    from kimi_cli.soul.toolset import KimiToolset
    from kosong.chat_provider import StreamedMessagePart, ThinkingEffort, TokenUsage
    from kosong.tooling import CallableTool2, Tool, ToolOk, ToolReturnValue

    class _EditParams(BaseModel):
        file_path: str = "solution.py"

    class _EditTool(CallableTool2[_EditParams]):
        name = "edit"
        description = "Dummy edit tool."
        params = _EditParams

        async def __call__(self, params: _EditParams) -> ToolReturnValue:
            return ToolOk(output="edited")

    class _BashParams(BaseModel):
        cmd: str = ""

    class _BashTool(CallableTool2[_BashParams]):
        name = "bash"
        description = "Dummy bash tool."
        params = _BashParams

        async def __call__(self, params: _BashParams) -> ToolReturnValue:
            return ToolOk(output="exit_code: 0\n1 passed")

    class _ScriptStream:
        def __init__(self, parts: list[StreamedMessagePart]) -> None:
            self._parts = iter(parts)

        def __aiter__(self) -> "_ScriptStream":
            return self

        async def __anext__(self) -> StreamedMessagePart:
            try:
                return next(self._parts)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

        @property
        def id(self) -> str | None:
            return "script"

        @property
        def usage(self) -> TokenUsage | None:
            return None

    class _ScriptProvider:
        """edit -> pytest (clean) -> pytest (redundant) -> text answer."""

        name = "script"

        def __init__(self) -> None:
            self._step = 0
            self.histories: list[list[Message]] = []

        @property
        def model_name(self) -> str:
            return "script"

        @property
        def thinking_effort(self) -> ThinkingEffort | None:
            return None

        async def generate(
            self, system_prompt: str, tools: "list[Tool]", history: list[Message]
        ) -> _ScriptStream:
            self.histories.append(list(history))
            self._step += 1
            if self._step == 1:
                return _ScriptStream(
                    [
                        ToolCall(
                            id="tc-edit",
                            function=ToolCall.FunctionBody(
                                name="edit", arguments='{"file_path":"solution.py"}'
                            ),
                        )
                    ]
                )
            if self._step in (2, 3):
                return _ScriptStream(
                    [
                        ToolCall(
                            id=f"tc-bash-{self._step}",
                            function=ToolCall.FunctionBody(
                                name="bash", arguments='{"cmd":"pytest -q"}'
                            ),
                        )
                    ]
                )
            return _ScriptStream([TextPart(text="all done")])

        def with_thinking(self, effort: ThinkingEffort) -> "_ScriptProvider":
            return self

    toolset = KimiToolset()
    toolset.add(_EditTool())
    toolset.add(_BashTool())

    runtime.config.loop_control.convergence_gate_enabled = True
    provider = _ScriptProvider()
    llm = LLM(chat_provider=provider, max_context_size=100_000, capabilities=set())
    llm_runtime = Runtime(
        config=runtime.config,
        llm=llm,
        session=runtime.session,
        builtin_args=runtime.builtin_args,
        denwa_renji=runtime.denwa_renji,
        approval=runtime.approval,
        labor_market=runtime.labor_market,
        environment=runtime.environment,
        notifications=runtime.notifications,
        background_tasks=runtime.background_tasks,
        skills=runtime.skills,
        oauth=runtime.oauth,
        additional_dirs=runtime.additional_dirs,
        skills_dirs=runtime.skills_dirs,
        role=runtime.role,
    )
    agent = Agent(
        name="Convergence Regression Agent",
        system_prompt="Test system prompt.",
        toolset=toolset,
        runtime=llm_runtime,
    )
    soul = KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    outcome = await soul._turn(Message(role="user", content="fix it"))

    # The redundant pytest (step 3) must not quit the turn: the model gets
    # step 4 and answers with text.
    assert len(provider.histories) >= 4
    assert outcome.final_message is not None
    assert not outcome.final_message.tool_calls
    assert outcome.final_message.extract_text(" ").strip() == "all done"
    # The directive rode the redundant tool result the model then read.
    last_history = provider.histories[3]
    assert REDUNDANT_VERIFICATION_DIRECTIVE in "\n".join(
        message.extract_text(" ") for message in last_history
    )
