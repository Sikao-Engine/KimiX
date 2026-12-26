"""Phase 6 Part B tests: trace-driven orchestration.

Covers:
  * complexity-based model routing tiers + single-provider pass-through +
    decision recording in token_ledger.jsonl
  * evidence-based capability escalation bounded to max 1 per turn and
    separate from transport failover
  * adaptive reasoning effort clamping (low/medium/high) + disabled by default
  * structured subagent handoff schema serialize/parse + durable transcript
    artifact id
  * risk-triggered specialist reviewers (security/concurrency/schema/test)
    with structured findings + supervisor/KimiSoul wiring
  * swarm policy max_subagents (default 16, explicit up to 64) + BudgetGuard
    blocking worker launches
  * LoopControl orchestration toggles
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Sequence

import orjson
import pytest
from kosong.chat_provider import StreamedMessagePart, TokenUsage
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import Tool, ToolError, ToolResult
from pydantic import ValidationError

import kimi_cli.soul.kimisoul as kimisoul_module
from kimi_cli.config import LoopControl, load_config_from_string
from kimi_cli.llm import LLM
from kimi_cli.repo.policy import (
    clear_policy_cache,
    load_repo_policy,
    parse_repo_policy,
    policy_max_subagents,
)
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.artifact_store import ArtifactStore
from kimi_cli.soul.budget_guard import BudgetGuard
from kimi_cli.soul.context import Context
from kimi_cli.soul.failure_analysis import analyze_failure
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.model_router import (
    CapabilityEscalationController,
    RouteDecision,
    RoutingContext,
    evaluate_capability_escalation,
    maybe_record_routing_decision,
    routing_context_for,
    select_model_role,
)
from kimi_cli.soul.reasoning_budget import (
    clamp_reasoning_effort,
    compute_reasoning_effort,
    maybe_compute_step_effort,
    resolve_supported_efforts,
)
from kimi_cli.soul.retry_policy import RetryPolicy
from kimi_cli.soul.specialist_review import (
    ReviewFinding,
    SpecialistReviewResult,
    analyze_specialist_review,
    detect_required_reviewers,
    parse_agent_findings,
    render_specialist_review_for_prompt,
    run_readonly_specialist_agent,
)
from kimi_cli.soul.task_plan import TaskProfile
from kimi_cli.soul.token_ledger import TaskTokenLedger
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.soul.working_state import WorkingStateStore
from kimi_cli.subagents.handoff import (
    SubagentHandoff,
    build_handoff_for_soul,
    build_structured_handoff,
    parse_handoff,
    render_handoff,
    serialize_handoff,
)
from kimi_cli.subagents import runner as subagent_runner
from kimi_cli.tools.swarm import (
    AgentSwarm,
    AgentSwarmParams,
    SwarmTask,
    _budget_block_reason,
    _run_swarm,
)
from kimi_cli.tools.swarm import best_of_n as _best_of_n  # noqa: F401


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class _Stream:
    def __init__(
        self,
        parts: Sequence[StreamedMessagePart],
        usage: TokenUsage | None = None,
        stream_id: str = "resp-orch",
    ) -> None:
        self._parts = list(parts)
        self._idx = 0
        self._usage = usage
        self._id = stream_id

    def __aiter__(self) -> _Stream:
        self._idx = 0
        return self

    async def __anext__(self) -> StreamedMessagePart:
        if self._idx >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._idx]
        self._idx += 1
        return part

    @property
    def id(self) -> str:
        return self._id

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


class _TextProvider:
    name = "orch-fake"

    def __init__(self, text: str = "done", *, model: str = "fake-model") -> None:
        self._text = text
        self._model = model
        self.calls: list[list[Message]] = []
        self.with_thinking_calls: list[str] = []
        self._effort: str | None = None

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def thinking_effort(self) -> str | None:
        return self._effort

    async def generate(
        self, system_prompt: str, tools: Sequence[Tool], history: Sequence[Message]
    ) -> _Stream:
        self.calls.append(list(history))
        return _Stream(
            [TextPart(text=self._text)],
            usage=TokenUsage(input_other=10, output=5),
        )

    def with_thinking(self, effort: str) -> _TextProvider:
        self.with_thinking_calls.append(effort)
        clone = _TextProvider(self._text, model=self._model)
        clone._effort = effort
        return clone


def _make_soul(runtime: Runtime, tmp_path: Path, *, toolset: Any | None = None) -> KimiSoul:
    agent = Agent(
        name="Orchestration Test Agent",
        system_prompt="Test system prompt.",
        toolset=toolset if toolset is not None else KimiToolset(),
        runtime=runtime,
    )
    return KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))


def _fake_llm(provider: Any, *, capabilities: set[str] | None = None) -> LLM:
    return LLM(
        chat_provider=provider,  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=capabilities if capabilities is not None else set(),
    )


def _bash_message(command: str, call_id: str) -> Message:
    return Message(
        role="assistant",
        content=[],
        tool_calls=[
            ToolCall(
                id=call_id,
                function=ToolCall.FunctionBody(
                    name="bash",
                    arguments=orjson.dumps({"command": command}).decode("utf-8"),
                ),
            )
        ],
    )


def _failing_result(output: str, call_id: str) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        return_value=ToolError(output=output, message="command failed", brief="failed"),
    )


def _unified_diff(path: str, added_lines: Sequence[str]) -> str:
    header = f"--- a/{path}\n+++ b/{path}\n@@ -0,0 +1,{len(added_lines)} @@\n"
    return header + "\n".join("+" + line for line in added_lines)


# ---------------------------------------------------------------------------
# B1: complexity-based model routing
# ---------------------------------------------------------------------------


class TestModelRouting:
    def test_complexity_tier_mapping(self) -> None:
        fast_roles = ["researcher", "sub_agent", "strong"]
        trivial = select_model_role(
            complexity="trivial",
            risk_level="low",
            configured_roles=fast_roles,
            provider_count=4,
        )
        assert trivial.tier == "trivial"
        assert trivial.selected_role == "researcher"
        assert trivial.pass_through is False
        assert trivial.risk_level == "low"

        exploration = select_model_role(
            "exploration", configured_roles=fast_roles, provider_count=4
        )
        assert exploration.tier == "trivial"
        assert exploration.selected_role == "researcher"

        standard = select_model_role(
            TaskProfile(complexity="standard", risk_level="low"),
            configured_roles=fast_roles,
            provider_count=4,
        )
        assert standard.tier == "standard"
        assert standard.selected_role == "primary"

        complex_role = select_model_role(
            complexity="complex",
            risk_level="medium",
            configured_roles=fast_roles,
            provider_count=4,
        )
        assert complex_role.tier == "complex"
        assert complex_role.selected_role == "strong"

        # High risk overrides even a standard-complexity prompt.
        high_risk = select_model_role(
            complexity="standard",
            risk_level="high",
            configured_roles=fast_roles,
            provider_count=4,
        )
        assert high_risk.tier == "complex"
        assert high_risk.selected_role == "strong"

        # No dedicated strong role configured -> primary.
        no_strong = select_model_role(
            complexity="complex",
            risk_level="high",
            configured_roles=["researcher", "sub_agent"],
            provider_count=3,
        )
        assert no_strong.selected_role == "primary"

    def test_preferred_models_override_and_model_name_resolution(self) -> None:
        trivial = select_model_role(
            complexity="trivial",
            risk_level="low",
            preferred_models={"trivial": "sub_agent"},
            configured_roles=["researcher", "sub_agent"],
            provider_count=3,
        )
        assert trivial.selected_role == "sub_agent"
        assert "preferred_models.trivial" in trivial.reason

        by_model = select_model_role(
            complexity="complex",
            risk_level="medium",
            preferred_models={"complex": "provider/strong-model"},
            configured_roles=["strong"],
            role_models={"strong": "provider/strong-model"},
            provider_count=2,
        )
        assert by_model.selected_role == "strong"
        assert by_model.model_hint == "provider/strong-model"

        # Unconfigured alias falls back to primary with an explanatory reason.
        unconfigured = select_model_role(
            complexity="complex",
            risk_level="medium",
            preferred_models={"complex": "strong"},
            configured_roles=["researcher"],
            provider_count=2,
        )
        assert unconfigured.selected_role == "primary"
        assert "not configured" in unconfigured.reason

    def test_single_provider_and_disabled_pass_through(self) -> None:
        single = select_model_role(
            complexity="complex",
            risk_level="high",
            configured_roles=[],
        )
        assert single.pass_through is True
        assert single.selected_role == "primary"
        assert single.enabled is True
        assert "single provider" in single.reason
        assert single.tier == "complex"

        explicit_single = select_model_role(
            complexity="trivial",
            risk_level="low",
            configured_roles=["researcher"],
            provider_count=1,
        )
        assert explicit_single.pass_through is True
        assert explicit_single.selected_role == "primary"

        disabled = select_model_role(
            complexity="trivial",
            risk_level="low",
            configured_roles=["researcher", "strong"],
            provider_count=3,
            enabled=False,
        )
        assert disabled.pass_through is True
        assert disabled.enabled is False
        assert "disabled" in disabled.reason
        assert disabled.selected_role == "primary"

    def test_routing_context_reads_repo_policy(self, tmp_path: Path) -> None:
        clear_policy_cache()
        try:
            (tmp_path / ".kimix").mkdir()
            (tmp_path / ".kimix" / "config.json").write_text(
                orjson.dumps(
                    {"routing": {"preferred_models": {"complex": "strong-role"}}}
                ).decode("utf-8"),
                encoding="utf-8",
            )
            ctx = routing_context_for(tmp_path)
            assert ctx.preferred_models == {"complex": "strong-role"}
            assert ctx.provider_count >= 1
        finally:
            clear_policy_cache()

    def test_routing_decision_recorded_in_token_ledger(self, tmp_path: Path) -> None:
        ledger_path = tmp_path / "token_ledger.jsonl"
        ledger = TaskTokenLedger.restore(ledger_path, root_session_id="root-1")
        decision = select_model_role(
            complexity="trivial",
            risk_level="low",
            configured_roles=["researcher", "strong"],
            provider_count=3,
        )
        record = maybe_record_routing_decision(
            ledger,
            decision,
            turn_id="turn-1",
            prompt="explain this typo",
        )
        assert record is not None
        lines = [
            orjson.loads(line)
            for line in ledger_path.read_bytes().splitlines()
            if line.strip()
        ]
        assert len(lines) == 1
        line = lines[0]
        assert line["kind"] == "_routing_decision"
        assert line["event"] == "route"
        assert line["tier"] == "trivial"
        assert line["risk_level"] == "low"
        assert line["selected_role"] == "researcher"
        assert line["reason"]
        assert line["turn_id"] == "turn-1"
        # Routing records are observable but do not count as LLM calls.
        assert ledger.entries() == []
        assert ledger.totals().calls == 0
        assert len(ledger.routing_decisions()) == 1
        restored = TaskTokenLedger.restore(ledger_path, root_session_id="root-1")
        assert restored.routing_decisions()[0]["selected_role"] == "researcher"

    @pytest.mark.asyncio
    async def test_kimisoul_turn_routing_records_and_restores_llm(
        self, runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime.session.custom_config["provider_dict"] = {
            "type": "openai_legacy",
            "model": "main-model",
            "url": "https://example.com",
        }
        runtime.config.loop_control.routing_enabled = True
        ledger_path = tmp_path / "token_ledger.jsonl"
        ledger = TaskTokenLedger.restore(
            ledger_path, root_session_id=runtime.session.id
        )
        runtime.token_ledger = ledger
        original_llm = runtime.llm
        routed_provider = _TextProvider("routed reply", model="cheap-model")
        routed_llm = _fake_llm(routed_provider)
        built: list[str] = []

        def _fake_build_role_llm(role: str, rt: Any, **kwargs: Any) -> Any:
            built.append(role)
            return routed_llm if role == "researcher" else None

        monkeypatch.setattr(
            "kimi_cli.soul.model_router.routing_context_for",
            lambda work_dir=None, **kw: RoutingContext(
                configured_roles=["researcher", "strong"],
                provider_count=3,
                preferred_models={"trivial": "researcher", "complex": "strong"},
            ),
        )
        monkeypatch.setattr(
            "kimi_cli.soul.model_router.build_role_llm", _fake_build_role_llm
        )
        monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
        soul = _make_soul(runtime, tmp_path)
        outcome = await soul._turn(
            Message(role="user", content=[TextPart(text="explain this typo")])
        )
        assert outcome.stop_reason == "no_tool_calls"
        assert built == ["researcher"]
        assert routed_provider.calls, "routed role provider must serve the turn"
        # Original LLM restored after the turn.
        assert runtime.llm is original_llm
        decisions = ledger.routing_decisions()
        assert len(decisions) == 1
        assert decisions[0]["event"] == "route"
        assert decisions[0]["tier"] == "trivial"
        assert decisions[0]["selected_role"] == "researcher"

    @pytest.mark.asyncio
    async def test_kimisoul_single_provider_passes_through(
        self, runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime.config.loop_control.routing_enabled = True
        runtime.session.custom_config["provider_dict"] = {
            "type": "openai_legacy",
            "model": "main-model",
            "url": "https://example.com",
        }
        runtime.llm = _fake_llm(_TextProvider("single provider reply"))
        ledger = TaskTokenLedger.restore(
            tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
        )
        runtime.token_ledger = ledger
        built: list[str] = []

        def _boom(role: str, rt: Any, **kwargs: Any) -> Any:
            built.append(role)
            raise AssertionError("single-provider setup must not build role LLMs")

        monkeypatch.setattr(
            "kimi_cli.soul.model_router.routing_context_for",
            lambda work_dir=None, **kw: RoutingContext(
                configured_roles=[],
                provider_count=1,
                preferred_models={},
            ),
        )
        monkeypatch.setattr("kimi_cli.soul.model_router.build_role_llm", _boom)
        monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
        soul = _make_soul(runtime, tmp_path)
        outcome = await soul._turn(
            Message(role="user", content=[TextPart(text="explain this typo")])
        )
        assert outcome.stop_reason == "no_tool_calls"
        assert built == []
        decisions = ledger.routing_decisions()
        assert decisions and decisions[0]["pass_through"] is True
        assert decisions[0]["selected_role"] == "primary"


# ---------------------------------------------------------------------------
# B2: evidence-based capability escalation
# ---------------------------------------------------------------------------


class TestCapabilityEscalation:
    def test_escalates_on_distinct_strategies_and_bounds_per_turn(self, tmp_path: Path) -> None:
        store = WorkingStateStore(tmp_path / "ws")
        store.begin_turn("t1", goal="Fix parser")
        store.record_edit("pkg/parser.py", reason="attempted fix")
        store.record_check("uv run pytest -q tests/test_parser.py", 1, passed=False)
        before_state = store.to_dict()
        analysis = analyze_failure(
            "FAILED tests/test_parser.py::test_parse - AssertionError\n"
            "tests/test_parser.py:5: AssertionError\n"
            "Traceback (most recent call last):\n"
            '  File "pkg/parser.py", line 2, in parse\n'
            "AssertionError: assert 1 == 2\n",
            changed_files=["pkg/parser.py"],
            env_recon=None,
            command_history=None,
        )
        decision = evaluate_capability_escalation(
            current_role="researcher",
            risk_level="low",
            distinct_strategies=2,
            failure_classes=["implementation_bug", "verification"],
            escalations_used=0,
            max_escalations=1,
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
            working_state_store=store,
            failure_analysis=analysis,
        )
        assert decision.escalate is True
        assert decision.from_role == "researcher"
        assert decision.to_role == "strong"
        assert "distinct" in decision.trigger
        ctx = decision.preserved_context
        assert "pkg/parser.py" in ctx.get("changed_files", [])
        assert "pkg/parser.py" in ctx.get("working_state_summary", "")
        assert ctx.get("failure_class") == "implementation_bug"
        assert ctx.get("failure_summary")
        assert store.to_dict() == before_state  # working state preserved intact

        # Strictly bounded: max 1 escalation per turn.
        bounded = evaluate_capability_escalation(
            current_role="researcher",
            risk_level="low",
            distinct_strategies=3,
            failure_classes=["implementation_bug"],
            escalations_used=1,
            max_escalations=1,
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
        )
        assert bounded.escalate is False
        assert bounded.trigger == "bounded"
        assert "exhausted" in bounded.reason

    def test_high_risk_and_no_trigger_and_disabled(self) -> None:
        one_failure = evaluate_capability_escalation(
            current_role="researcher",
            risk_level="low",
            distinct_strategies=1,
            failure_classes=["implementation_bug"],
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
        )
        assert one_failure.escalate is False
        assert one_failure.trigger == "none"

        non_relevant = evaluate_capability_escalation(
            current_role="researcher",
            risk_level="low",
            distinct_strategies=3,
            failure_classes=["pre_existing", "flaky"],
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
        )
        assert non_relevant.escalate is False

        high_risk = evaluate_capability_escalation(
            current_role="primary",
            risk_level="high",
            distinct_strategies=0,
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
        )
        assert high_risk.escalate is True
        assert high_risk.to_role == "strong"
        assert high_risk.trigger == "high_risk"

        # Fast role with only primary configured escalates back to primary.
        back_to_primary = evaluate_capability_escalation(
            current_role="researcher",
            risk_level="high",
            distinct_strategies=0,
            configured_roles=["researcher"],
        )
        assert back_to_primary.escalate is True
        assert back_to_primary.to_role == "primary"

        disabled = evaluate_capability_escalation(
            current_role="researcher",
            risk_level="high",
            distinct_strategies=2,
            configured_roles=["researcher", "strong"],
            enabled=False,
        )
        assert disabled.escalate is False
        assert disabled.trigger == "disabled"

    def test_controller_resets_per_turn_and_bounds_to_one(self) -> None:
        controller = CapabilityEscalationController(enabled=True, max_per_turn=1)
        controller.begin_turn("t1")
        first = controller.evaluate(
            current_role="primary",
            risk_level="high",
            configured_roles=["strong"],
        )
        assert first.escalate is True
        assert controller.escalations_used == 1
        second = controller.evaluate(
            current_role="primary",
            risk_level="high",
            configured_roles=["strong"],
        )
        assert second.escalate is False
        assert controller.escalations_used == 1
        controller.begin_turn("t2")
        assert controller.escalations_used == 0
        third = controller.evaluate(
            current_role="primary",
            risk_level="high",
            configured_roles=["strong"],
        )
        assert third.escalate is True

    def test_retry_policy_escalation_separate_from_transport_failover(self) -> None:
        policy = RetryPolicy(
            max_strategies=3,
            enabled=True,
            capability_escalation_enabled=True,
        )
        policy.begin_turn("t1", max_strategies=3)
        analysis_a = analyze_failure(
            "FAILED tests/test_a.py::test_a - AssertionError: assert 1 == 2\n"
            "tests/test_a.py:5: AssertionError\n",
            changed_files=["pkg/a.py"],
            env_recon=None,
            command_history=None,
        )
        analysis_b = analyze_failure(
            "FAILED tests/test_b.py::test_b - AssertionError: assert 2 == 3\n"
            "tests/test_b.py:7: AssertionError\n",
            changed_files=["pkg/b.py"],
            env_recon=None,
            command_history=None,
        )
        first = policy.record_failure(analysis_a, command="pytest tests/test_a.py -q")
        second = policy.record_failure(analysis_b, command="pytest tests/test_b.py -q")
        # Adaptive retry policy itself has not emitted a blocker (max=3) and
        # transport failover is untouched; capability escalation is separate.
        assert first.action == "none"
        assert second.action == "none"
        assert policy.blocker_report is None

        decision = policy.evaluate_capability_escalation(
            current_role="researcher",
            risk_level="low",
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
            record=True,
        )
        assert decision.escalate is True
        assert decision.to_role == "strong"
        assert policy.capability_escalations_used == 1
        # Strict max 1 per turn.
        again = policy.evaluate_capability_escalation(
            current_role="researcher",
            risk_level="low",
            configured_roles=["researcher", "strong"],
            preferred_models={"escalate": "strong"},
            record=True,
        )
        assert again.escalate is False
        assert policy.capability_escalations_used == 1
        policy.begin_turn("t2")
        assert policy.capability_escalations_used == 0

    @pytest.mark.asyncio
    async def test_kimisoul_capability_escalation_wired_and_bounded(
        self, runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        runtime.session.custom_config["provider_dict"] = {
            "type": "openai_legacy",
            "model": "main-model",
            "url": "https://example.com",
        }
        lc = runtime.config.loop_control
        lc.adaptive_retry_enabled = True
        lc.capability_escalation_enabled = True
        lc.failure_retry_max_strategies = 5
        ledger = TaskTokenLedger.restore(
            tmp_path / "token_ledger.jsonl", root_session_id=runtime.session.id
        )
        runtime.token_ledger = ledger
        escalated_provider = _TextProvider("strong model reply", model="strong-model")
        escalated_llm = _fake_llm(escalated_provider)
        built: list[str] = []

        def _fake_build_role_llm(role: str, rt: Any, **kwargs: Any) -> Any:
            built.append(role)
            return escalated_llm if role == "strong" else None

        monkeypatch.setattr(
            "kimi_cli.soul.model_router.routing_context_for",
            lambda work_dir=None, **kw: RoutingContext(
                configured_roles=["researcher", "strong"],
                provider_count=3,
                preferred_models={"escalate": "strong"},
            ),
        )
        monkeypatch.setattr(
            "kimi_cli.soul.model_router.build_role_llm", _fake_build_role_llm
        )
        monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
        soul = _make_soul(runtime, tmp_path)
        original_llm = runtime.llm
        soul._current_turn_id = "t1"
        soul._current_turn_user_text = "fix the failing parser tests"
        soul._task_profile = TaskProfile(complexity="standard", risk_level="low")
        soul._route_decision = RouteDecision(
            tier="trivial",
            complexity="trivial",
            risk_level="low",
            selected_role="researcher",
            reason="test setup",
        )
        ws = WorkingStateStore(tmp_path / "ws")
        ws.begin_turn("t1", goal="fix parser")
        ws.record_edit("pkg/parser.py", reason="attempted fix")
        soul._working_state_store = ws

        failure_a = _failing_result(
            "FAILED tests/test_a.py::test_a - AssertionError: assert 1 == 2\n"
            "tests/test_a.py:5: AssertionError\n"
            "Traceback (most recent call last):\n"
            '  File "pkg/a.py", line 3, in f\n'
            "AssertionError: assert 1 == 2\nexit_code: 1\n",
            "c1",
        )
        failure_b = _failing_result(
            "FAILED tests/test_b.py::test_b - AssertionError: assert 2 == 3\n"
            "tests/test_b.py:7: AssertionError\n"
            "Traceback (most recent call last):\n"
            '  File "pkg/b.py", line 4, in g\n'
            "AssertionError: assert 2 == 3\nexit_code: 1\n",
            "c2",
        )
        failure_c = _failing_result(
            "FAILED tests/test_c.py::test_c - AssertionError: assert 3 == 4\n"
            "tests/test_c.py:9: AssertionError\n"
            "Traceback (most recent call last):\n"
            '  File "pkg/c.py", line 5, in h\n'
            "AssertionError: assert 3 == 4\nexit_code: 1\n",
            "c3",
        )
        soul._observe_step_failures(
            [failure_a], _bash_message("pytest tests/test_a.py -q", "c1")
        )
        assert soul._capability_escalation_active is False
        assert runtime.llm is original_llm

        soul._observe_step_failures(
            [failure_b], _bash_message("pytest tests/test_b.py -q", "c2")
        )
        assert soul._capability_escalation_active is True
        assert runtime.llm is escalated_llm
        assert built == ["strong"]
        assert soul._capability_escalations_used == 1
        assert soul._ledger_call_kind() == "escalated"

        escalations = [
            record
            for record in ledger.routing_decisions()
            if record.get("event") == "capability_escalation"
        ]
        assert len(escalations) == 1
        assert escalations[0]["call_kind"] == "escalated"
        assert escalations[0]["to_role"] == "strong"
        assert escalations[0]["preserved_context"]["changed_files"] == ["pkg/parser.py"]
        assert escalations[0]["preserved_context"]["failure_class"]

        # A third distinct failure never escalates twice in one turn.
        soul._observe_step_failures(
            [failure_c], _bash_message("pytest tests/test_c.py -q", "c3")
        )
        assert soul._capability_escalations_used == 1
        assert runtime.llm is escalated_llm
        assert built == ["strong"]
        assert (
            len(
                [
                    r
                    for r in ledger.routing_decisions()
                    if r.get("event") == "capability_escalation"
                ]
            )
            == 1
        )

        injected = await soul._maybe_inject_failure_recovery()
        assert injected is True
        last = soul.context.history[-1]
        assert last.role == "user"
        text = last.extract_text(" ")
        assert "[capability-escalation]" in text
        assert "pkg/parser.py" in text
        assert "researcher" in text and "strong" in text

        await soul._restore_turn_llm()
        assert runtime.llm is original_llm


# ---------------------------------------------------------------------------
# B3: adaptive reasoning budgets
# ---------------------------------------------------------------------------


class TestAdaptiveReasoning:
    def test_effort_levels_and_clamping(self) -> None:
        trivial = compute_reasoning_effort(complexity="trivial", risk_level="low")
        assert trivial.effort == "low"
        assert trivial.selected_effort == "low"
        assert trivial.clamped is False

        lookup = compute_reasoning_effort(pure_lookup=True, phase="read")
        assert lookup.selected_effort == "low"

        simple_edit = compute_reasoning_effort(simple_edit_clean_parse=True)
        assert simple_edit.selected_effort == "low"

        standard = compute_reasoning_effort(complexity="standard", risk_level="low")
        assert standard.effort == "medium"
        assert standard.selected_effort == "medium"

        for kwargs in (
            {"complexity": "complex", "risk_level": "low"},
            {"complexity": "standard", "risk_level": "high"},
            {"planning": True},
            {"repeated_test_failure": True},
            {"consecutive_failures": 2},
            {"post_escalation": True},
            {"uncertainty": 0.9},
        ):
            decision = compute_reasoning_effort(**kwargs)
            assert decision.effort == "high", kwargs
            assert decision.selected_effort == "high"

        # Clamping to provider-supported efforts.
        low_to_medium, clamped = clamp_reasoning_effort("low", {"medium", "high"})
        assert (low_to_medium, clamped) == ("medium", True)
        high_to_medium, clamped = clamp_reasoning_effort("high", {"low", "medium"})
        assert (high_to_medium, clamped) == ("medium", True)
        high_ok, clamped = clamp_reasoning_effort("high", {"low", "high"})
        assert (high_ok, clamped) == ("high", False)
        medium_to_low, clamped = clamp_reasoning_effort("medium", {"low"})
        assert (medium_to_low, clamped) == ("low", True)

        clamped_decision = compute_reasoning_effort(
            complexity="complex",
            risk_level="high",
            supported_efforts={"low", "medium"},
        )
        assert clamped_decision.effort == "high"
        assert clamped_decision.selected_effort == "medium"
        assert clamped_decision.clamped is True

        custom_default = compute_reasoning_effort(
            complexity="standard",
            risk_level="low",
            default_effort="high",
            supported_efforts={"low", "medium", "high"},
        )
        assert custom_default.selected_effort == "high"

    def test_supported_efforts_resolution(self) -> None:
        source = SimpleNamespace(
            model_config=SimpleNamespace(supported_efforts={"low", "medium"})
        )
        assert resolve_supported_efforts(source) == ("low", "medium")
        assert resolve_supported_efforts(SimpleNamespace(_supported_efforts={"high"})) == ("high",)
        assert resolve_supported_efforts(None) == ()

    def test_disabled_by_default_and_toggle_config(self) -> None:
        lc = LoopControl()
        assert lc.routing_enabled is False
        assert lc.capability_escalation_enabled is False
        assert lc.capability_escalation_max_per_turn == 1
        assert lc.adaptive_reasoning_enabled is False
        assert lc.adaptive_reasoning_default_effort == "medium"
        assert lc.specialist_review_enabled is False
        assert lc.specialist_review_agent_enabled is False
        assert maybe_compute_step_effort(enabled=False, complexity="complex") is None

        cfg = load_config_from_string(
            '{"loop_control": {'
            '"routing_enabled": false, '
            '"capability_escalation_enabled": true, '
            '"adaptive_reasoning_enabled": true, '
            '"adaptive_reasoning_default_effort": "high", '
            '"specialist_review_enabled": true, '
            '"specialist_review_agent_enabled": true}}'
        )
        assert cfg.loop_control.routing_enabled is False
        assert cfg.loop_control.capability_escalation_enabled is True
        assert cfg.loop_control.adaptive_reasoning_enabled is True
        assert cfg.loop_control.adaptive_reasoning_default_effort == "high"
        assert cfg.loop_control.specialist_review_enabled is True
        assert cfg.loop_control.specialist_review_agent_enabled is True

    def test_kimisoul_adaptive_reasoning_failure_isolated_and_off_by_default(
        self, runtime: Runtime, tmp_path: Path
    ) -> None:
        provider = _TextProvider("unused")
        provider._effort = "max"
        supported_provider = _TextProvider("unused")
        supported_provider._effort = "low"
        from kimi_cli.config import LLMModel

        runtime.llm = LLM(
            chat_provider=supported_provider,  # type: ignore[arg-type]
            max_context_size=100_000,
            capabilities={"thinking"},
            model_config=LLMModel(
                model="claude-sonnet-5",
                max_context_size=200_000,
                supported_efforts={"low", "medium"},
            ),
        )
        soul = _make_soul(runtime, tmp_path)
        soul._task_profile = TaskProfile(complexity="complex", risk_level="high")

        # Default off: provider passes through untouched.
        assert soul._loop_control.adaptive_reasoning_enabled is False
        assert soul._apply_adaptive_reasoning(provider) is provider
        assert provider.with_thinking_calls == []

        # Opt-in: complex/high-risk -> high, clamped to supported medium.
        soul._loop_control.adaptive_reasoning_enabled = True
        clamped = soul._apply_adaptive_reasoning(provider)
        assert clamped is not provider
        assert provider.with_thinking_calls == ["medium"]
        assert clamped.thinking_effort == "medium"
        assert soul._last_reasoning_budget is not None
        assert soul._last_reasoning_budget.effort == "high"
        assert soul._last_reasoning_budget.selected_effort == "medium"
        assert soul._last_reasoning_budget.clamped is True

        # Standard step -> configured default medium.
        soul._task_profile = TaskProfile(complexity="standard", risk_level="low")
        medium_provider = _TextProvider("unused")
        medium_provider._effort = "low"
        standard = soul._apply_adaptive_reasoning(medium_provider)
        assert medium_provider.with_thinking_calls == ["medium"]
        assert standard.thinking_effort == "medium"


# ---------------------------------------------------------------------------
# B4: structured subagent handoff
# ---------------------------------------------------------------------------


class TestStructuredHandoff:
    def test_serialize_parse_roundtrip_and_render(self) -> None:
        handoff = SubagentHandoff(
            status="partial",
            summary="Fixed parser bug; one edge case remains",
            evidence_refs=[
                "pkg/parser.py:42",
                "artifact:art_0123456789abcdef",
                "`uv run pytest -q tests/test_parser.py` (exit 0)",
            ],
            changed_files=["pkg/parser.py", "tests/test_parser.py"],
            confidence="medium",
            remaining_questions_or_risks=["Handle CRLF edge case"],
            transcript_artifact_id="art_0123456789abcdef",
            agent_id="a1234",
            subagent_type="coder",
        )
        serialized = serialize_handoff(handoff)
        parsed = parse_handoff(serialized)
        assert isinstance(parsed, SubagentHandoff)
        assert parsed.status == "partial"
        assert parsed.summary == handoff.summary
        assert parsed.evidence_refs == handoff.evidence_refs
        assert parsed.changed_files == handoff.changed_files
        assert parsed.confidence == "medium"
        assert parsed.remaining_questions_or_risks == ["Handle CRLF edge case"]
        assert parsed.transcript_artifact_id == "art_0123456789abcdef"
        assert parsed.agent_id == "a1234"
        assert parsed.subagent_type == "coder"
        assert parsed.created_at == handoff.created_at
        assert serialize_handoff(parsed.to_dict()) == serialized
        assert parse_handoff(handoff.to_dict()).summary == handoff.summary

        rendered = render_handoff(handoff)
        assert "## Structured Handoff" in rendered
        assert "status: partial" in rendered
        assert "confidence: medium" in rendered
        assert "pkg/parser.py:42" in rendered
        assert "art_0123456789abcdef" in rendered
        assert "Handle CRLF edge case" in rendered

        fenced = "```json\n" + serialized + "\n```"
        assert parse_handoff(fenced).status == "partial"
        with pytest.raises(ValueError):
            parse_handoff("not json at all")

    def test_build_structured_handoff_persists_transcript_artifact_id(
        self, tmp_path: Path
    ) -> None:
        store = WorkingStateStore(tmp_path / "ws")
        store.begin_turn("t1", goal="Fix parser")
        store.record_edit(
            "pkg/parser.py", reason="fix empty input", diff_artifact_id="art_diff0000000000"
        )
        store.record_check(
            "uv run pytest -q tests/test_parser.py", 0, passed=True,
            covered_files=["pkg/parser.py"], file_versions=store.file_versions(),
        )
        store.record_fact("Parser rejects empty input", "pkg/parser.py:42")

        artifact_store = ArtifactStore(tmp_path / "session")
        handoff = build_structured_handoff(
            final_response="Fixed the parser bug and verified the test suite.",
            working_state_store=store,
            artifact_store=artifact_store,
            agent_id="a1",
            subagent_type="coder",
        )
        assert handoff.status == "completed"
        assert handoff.confidence == "high"
        assert handoff.changed_files == ["pkg/parser.py"]
        assert handoff.summary.startswith("Fixed the parser bug")
        assert any("tests/test_parser.py" in ref for ref in handoff.evidence_refs)
        assert "pkg/parser.py:42" in handoff.evidence_refs
        assert any("art_diff0000000000" in ref for ref in handoff.evidence_refs)
        assert handoff.transcript_artifact_id is not None
        assert handoff.transcript_artifact_id.startswith("art_")
        assert artifact_store.exists(handoff.transcript_artifact_id)
        assert "Fixed the parser bug" in artifact_store.read_all(
            handoff.transcript_artifact_id
        )
        assert f"artifact:{handoff.transcript_artifact_id}" in handoff.evidence_refs
        assert handoff.remaining_questions_or_risks == []

        # Unverified edits surface as risks and lower confidence.
        unverified_store = WorkingStateStore(tmp_path / "ws2")
        unverified_store.begin_turn("t2", goal="Edit without tests")
        unverified_store.record_edit("pkg/unverified.py")
        unverified = build_structured_handoff(
            final_response="Edited the module.",
            working_state_store=unverified_store,
            transcript_artifact_id="art_existing123456",
        )
        assert unverified.status == "partial"
        assert unverified.confidence == "medium"
        assert any("pkg/unverified.py" in risk for risk in unverified.remaining_questions_or_risks)
        assert unverified.transcript_artifact_id == "art_existing123456"

    def test_build_handoff_for_soul_and_runner_helper(self, tmp_path: Path) -> None:
        store = WorkingStateStore(tmp_path / "ws")
        store.begin_turn("t1", goal="Fix parser")
        store.record_edit("pkg/parser.py")
        store.record_check("uv run pytest -q", 0, passed=True)
        artifact_store = ArtifactStore(tmp_path / "session")
        child_runtime = SimpleNamespace(
            working_state_store=store,
            artifact_store=artifact_store,
            session=None,
        )
        soul = SimpleNamespace(runtime=child_runtime, _working_state_store=None)
        handoff = build_handoff_for_soul(
            soul,
            None,
            final_response="Fixed parser and tests pass.",
            agent_id="a42",
            subagent_type="coder",
        )
        assert handoff is not None
        assert handoff.transcript_artifact_id is not None
        assert artifact_store.exists(handoff.transcript_artifact_id)
        assert handoff.changed_files == ["pkg/parser.py"]

        text = subagent_runner._subagent_structured_handoff_text(
            soul,
            None,
            final_response="Fixed parser and tests pass.",
            agent_id="a42",
            subagent_type="coder",
            transcript_artifact_id=handoff.transcript_artifact_id,
        )
        assert text is not None
        assert "## Structured Handoff" in text
        assert "transcript_artifact_id: art_" in text
        assert "pkg/parser.py" in text


# ---------------------------------------------------------------------------
# B5: risk-triggered specialist reviewers
# ---------------------------------------------------------------------------


class TestSpecialistReview:
    def _risky_diffs(self) -> dict[str, str]:
        return {
            "src/auth/login.py": _unified_diff(
                "src/auth/login.py",
                [
                    'API_KEY = "sk-1234567890abcdef"',
                    'subprocess.run(["sh", "-c", cmd], shell=True)',
                    "def authenticate(user, password):",
                    'open("../" + filename)',
                    'raise RuntimeError("bad credentials")',
                ],
            ),
            "src/worker/queue.py": _unified_diff(
                "src/worker/queue.py",
                [
                    "lock = asyncio.Lock()",
                    "shared_cache = {}",
                    "async with lock:",
                    "    atomic_write(path, data)",
                ],
            ),
            "src/db/schema.py": _unified_diff(
                "src/db/schema.py",
                [
                    'conn.execute("ALTER TABLE users ADD COLUMN age INTEGER")',
                    "class UserConfig(BaseModel):",
                    "    model_config = {}",
                    '"kind": "llm_call"',
                ],
            ),
        }

    def test_triggers_security_concurrency_schema_and_test_coverage(self) -> None:
        result = analyze_specialist_review(self._risky_diffs())
        assert result.reviewers == [
            "security",
            "concurrency",
            "schema",
            "test_coverage",
        ]
        assert detect_required_reviewers(self._risky_diffs()) == result.reviewers
        assert result.checklists
        assert "security" in result.checklists
        assert "concurrency" in result.checklists
        assert "schema" in result.checklists
        assert "test_coverage" in result.checklists

        by_reviewer: dict[str, list[ReviewFinding]] = {}
        for finding in result.findings:
            by_reviewer.setdefault(finding.reviewer, []).append(finding)
            payload = finding.to_dict()
            assert {"severity", "location", "issue", "suggested_fix"} <= set(payload)
            assert finding.severity in {"critical", "high", "medium", "low", "info"}
            assert finding.issue
            assert finding.suggested_fix
            if finding.line > 0:
                assert ":" in finding.location()

        security = by_reviewer["security"]
        assert any(
            f.severity == "critical"
            and f.path == "src/auth/login.py"
            and f.line == 1
            and "secret" in f.issue.lower()
            for f in security
        )
        assert any(
            f.severity == "high"
            and f.path == "src/auth/login.py"
            and f.line == 2
            for f in security
        )
        concurrency = by_reviewer["concurrency"]
        assert any(
            f.path == "src/worker/queue.py" and f.line == 1 for f in concurrency
        )
        schema = by_reviewer["schema"]
        assert any(
            f.path == "src/db/schema.py"
            and f.severity == "high"
            and "sqlite" in f.issue.lower()
            for f in schema
        )
        coverage = by_reviewer["test_coverage"]
        assert any(
            f.path == "src/auth/login.py"
            and f.severity == "medium"
            and "without corresponding test" in f.issue.lower()
            for f in coverage
        )
        assert any(
            f.path == "src/auth/login.py"
            and f.line == 5
            and f.severity == "low"
            and "error" in f.issue.lower()
            for f in coverage
        )
        rendered = render_specialist_review_for_prompt(result)
        assert "## Specialist Review Findings" in rendered
        assert "triggered_reviewers: security, concurrency, schema, test_coverage" in rendered

    def test_clean_docs_only_and_matching_tests_do_not_trigger(self) -> None:
        docs = analyze_specialist_review(
            {"README.md": _unified_diff("README.md", ["Documentation update"])}
        )
        assert docs.reviewers == []
        assert docs.findings == []
        assert render_specialist_review_for_prompt(docs) == ""

        matched = analyze_specialist_review(
            {
                "pkg/parser.py": _unified_diff("pkg/parser.py", ["return value"]),
                "tests/test_parser.py": _unified_diff(
                    "tests/test_parser.py", ["def test_parser():", "    assert True"]
                ),
            }
        )
        assert "test_coverage" not in matched.reviewers
        assert matched.reviewers == []

    def test_supervisor_specialist_review_section_wiring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kimix.utils import supervisor

        diffs = self._risky_diffs()
        monkeypatch.setattr(
            "kimi_cli.soul.specialist_review.collect_git_review_inputs",
            lambda work_dir, **kwargs: (sorted(diffs), diffs),
        )
        directory = tmp_path / ".kimix_cache" / "spvs_x"
        directory.mkdir(parents=True)
        section = supervisor._specialist_review_section(directory, tmp_path)
        assert "## Specialist Review Findings" in section
        assert "security" in section
        assert (directory / "specialist_review.json").exists()
        payload = orjson.loads((directory / "specialist_review.json").read_bytes())
        assert "security" in payload["reviewers"]

        prompt = supervisor._review_prompt(
            "implement a feature",
            directory / "plan",
            "report",
            False,
            specialist_review=section,
        )
        assert "## Review instructions" in prompt
        assert prompt.index("## Review instructions") < prompt.index(
            "## Specialist Review Findings"
        )
        # No specialist section passed -> prompt unchanged/backward compatible.
        plain = supervisor._review_prompt(
            "implement a feature", directory / "plan", "report", False
        )
        assert "## Specialist Review Findings" not in plain

    @pytest.mark.asyncio
    async def test_kimisoul_specialist_review_gate_opt_in(
        self, runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        soul = _make_soul(runtime, tmp_path)
        assert soul._loop_control.specialist_review_enabled is False
        # Disabled by default: analyzer is never invoked.
        monkeypatch.setattr(
            "kimi_cli.soul.specialist_review.analyze_specialist_review",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not run")),
        )
        assert await soul._maybe_specialist_review_gate() is None

        monkeypatch.undo()
        ws = WorkingStateStore(tmp_path / "ws")
        ws.begin_turn("t1", goal="auth fix")
        ws.record_edit("src/auth/login.py")
        soul._working_state_store = ws
        soul._loop_control.specialist_review_enabled = True
        fake_result = SpecialistReviewResult(
            reviewers=["security"],
            findings=[
                ReviewFinding(
                    reviewer="security",
                    severity="high",
                    path="src/auth/login.py",
                    line=3,
                    issue="Authentication/authorization logic touched",
                    suggested_fix="Add negative-path auth tests.",
                )
            ],
            checklists={"security": ["Verify auth checks"]},
        )
        monkeypatch.setattr(
            "kimi_cli.soul.specialist_review.analyze_specialist_review",
            lambda *a, **kw: fake_result,
        )
        message = await soul._maybe_specialist_review_gate()
        assert message is not None
        assert "high-severity" in message
        assert "src/auth/login.py:3" in message
        assert soul._last_specialist_review is not None
        assert soul._last_specialist_review["reviewers"] == ["security"]
        # One nudge per turn.
        assert await soul._maybe_specialist_review_gate() is None

    @pytest.mark.asyncio
    async def test_readonly_agent_hook_failure_isolated_and_parse(self) -> None:
        result = SpecialistReviewResult(
            reviewers=["security"],
            findings=[
                ReviewFinding(
                    reviewer="security",
                    severity="medium",
                    path="a.py",
                    line=1,
                    issue="issue",
                    suggested_fix="fix",
                )
            ],
        )
        # No parent session -> no-op, never raises.
        assert await run_readonly_specialist_agent(result, parent_session=None) == []
        parsed = parse_agent_findings(
            'Here are the findings:\n[{"reviewer": "security", "severity": "high", '
            '"path": "src/x.py", "line": 7, "issue": "SQL injection", '
            '"suggested_fix": "parameterize"}]',
            default_reviewers=["security"],
        )
        assert len(parsed) == 1
        assert parsed[0].severity == "high"
        assert parsed[0].location() == "src/x.py:7"
        assert parsed[0].suggested_fix == "parameterize"
        assert parse_agent_findings("not json") == []


# ---------------------------------------------------------------------------
# B4: swarm max_subagents + budget guard
# ---------------------------------------------------------------------------


class _SwarmSession:
    def __init__(self, work_dir: Path, *, budget_reason: str | None = None) -> None:
        self.work_dir = work_dir
        self.custom_data: dict[str, Any] = {}
        self.custom_config: dict[str, Any] = {}
        if budget_reason is not None:
            self._cli = SimpleNamespace(
                soul=SimpleNamespace(budget_dispatch_block_reason=lambda: budget_reason)
            )
        else:
            self._cli = None


class TestSwarmSafeguards:
    def test_policy_max_subagents_default_16_and_explicit_up_to_64(
        self, tmp_path: Path
    ) -> None:
        clear_policy_cache()
        try:
            repo = tmp_path / "repo"
            repo.mkdir()
            assert load_repo_policy(repo).scope.max_subagents == 16
            assert policy_max_subagents(repo) == 16

            (repo / ".kimix").mkdir()
            cfg = repo / ".kimix" / "config.json"
            cfg.write_text(
                orjson.dumps({"scope": {"max_subagents": 64}}).decode("utf-8"),
                encoding="utf-8",
            )
            assert policy_max_subagents(repo) == 64
            assert load_repo_policy(repo).scope.max_subagents == 64

            clear_policy_cache()
            cfg.write_text(
                orjson.dumps({"scope": {"max_subagents": 32}}).decode("utf-8"),
                encoding="utf-8",
            )
            assert policy_max_subagents(repo) == 32

            with pytest.raises(ValidationError):
                parse_repo_policy({"scope": {"max_subagents": 65}})
            with pytest.raises(ValidationError):
                parse_repo_policy({"scope": {"max_subagents": 0}})

            # Invalid >64 config degrades to default 16.
            clear_policy_cache()
            cfg.write_text(
                orjson.dumps({"scope": {"max_subagents": 100}}).decode("utf-8"),
                encoding="utf-8",
            )
            assert policy_max_subagents(repo) == 16
        finally:
            clear_policy_cache()

    @pytest.mark.asyncio
    async def test_swarm_enforces_policy_cap_at_call_time(self, tmp_path: Path) -> None:
        clear_policy_cache()
        try:
            repo = tmp_path / "repo"
            repo.mkdir()
            swarm = AgentSwarm(_SwarmSession(repo))  # type: ignore[arg-type]
            params_17 = AgentSwarmParams(
                description="fan out",
                prompt_template="Do {{item}}",
                items=[f"item-{i}" for i in range(17)],
            )
            error = await swarm._enforce_subagent_policy(params_17)
            assert error is not None and error.is_error
            assert "Max 16" in error.message

            (repo / ".kimix").mkdir()
            cfg = repo / ".kimix" / "config.json"
            cfg.write_text(
                orjson.dumps({"scope": {"max_subagents": 64}}).decode("utf-8"),
                encoding="utf-8",
            )
            assert await swarm._enforce_subagent_policy(params_17) is None
            params_65 = AgentSwarmParams(
                description="too many",
                prompt_template="Do {{item}}",
                items=[f"item-{i}" for i in range(65)],
            )
            error_65 = await swarm._enforce_subagent_policy(params_65)
            assert error_65 is not None and "Max 64" in error_65.message
        finally:
            clear_policy_cache()

    def test_budget_block_reason_uses_soul_hook_and_budget_guard(
        self, tmp_path: Path
    ) -> None:
        hook_session = _SwarmSession(
            tmp_path, budget_reason="[budget-exhausted] Task budget exhausted test"
        )
        assert "[budget-exhausted]" in (_budget_block_reason(hook_session) or "")

        runtime = SimpleNamespace(
            soul=SimpleNamespace(
                budget_dispatch_block_reason=lambda: "[budget-exhausted] runtime soul"
            )
        )
        reason = _budget_block_reason(SimpleNamespace(), runtime)
        assert reason is not None and "runtime soul" in reason

        ledger = TaskTokenLedger.restore(
            tmp_path / "token_ledger.jsonl", root_session_id="r1"
        )
        guard = BudgetGuard(ledger, LoopControl(task_token_budget=100))
        guard.begin_turn("t1")
        ledger.record_usage(
            TokenUsage(input_other=150, output=0),
            call_kind="main",
            model="kimi-k2-0905-preview",
            turn_id="t1",
        )
        soul = SimpleNamespace(_budget_guard=guard)
        session = SimpleNamespace(_cli=SimpleNamespace(soul=soul))
        reason = _budget_block_reason(session)
        assert reason is not None
        assert "budget" in reason.lower()

    @pytest.mark.asyncio
    async def test_budget_guard_blocks_swarm_batch_and_worker_launch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reason = "[budget-exhausted] Task budget exhausted (1,000 tokens, $0.0100); refusing"
        session = _SwarmSession(tmp_path, budget_reason=reason)
        spawned: list[Any] = []

        async def _fake_run_subagent_task(task: SwarmTask, subagent_type: str, parent: Any):
            spawned.append(task)
            raise AssertionError("worker must not spawn when budget is exhausted")

        monkeypatch.setattr(
            "kimi_cli.tools.swarm._run_subagent_task", _fake_run_subagent_task
        )
        tool = AgentSwarm(session)  # type: ignore[arg-type]
        result = await tool(
            AgentSwarmParams(
                description="budget swarm",
                prompt_template="Do {{item}}",
                items=["a", "b"],
            )
        )
        assert result.is_error is True
        assert "budget" in result.message.lower()
        assert spawned == []

        # Per-worker guard in _run_swarm blocks mid-batch launches too.
        tasks = [SwarmTask(prompt="a", agent_id=None, index=0), SwarmTask(prompt="b", agent_id=None, index=1)]
        results = await _run_swarm(tasks, "coder", session)  # type: ignore[arg-type]
        assert len(results) == 2
        assert all(r.success is False for r in results)
        assert all("budget" in (r.error or "").lower() for r in results)
        assert spawned == []
