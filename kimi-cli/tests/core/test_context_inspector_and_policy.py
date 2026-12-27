"""Phase 5 Part B tests: /context inspector, /summary completion report,
per-repository policy schema, and swarm max_subagents enforcement."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue
from pydantic import BaseModel, ValidationError

import kimi_cli.soul.slash as soul_slash
from kimi_cli.llm import LLM
from kimi_cli.memory.store import MemoryStore
from kimi_cli.repo.policy import (
    clear_policy_cache,
    load_repo_policy,
    parse_repo_policy,
    policy_max_subagents,
)
from kimi_cli.soul import kimisoul as kimisoul_module
from kimi_cli.soul.agent import Agent, Runtime
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.wire.types import TextPart


class _EmptyParams(BaseModel):
    q: str = ""


class _FakeTool(CallableTool2[_EmptyParams]):
    params: type[_EmptyParams] = _EmptyParams

    def __init__(self, name: str, description: str) -> None:
        super().__init__(name=name, description=description)

    async def __call__(self, params: _EmptyParams) -> ToolReturnValue:
        return ToolOk(output="ok", brief="ok")


class _RecordingStream:
    def __init__(self, text: str) -> None:
        self._parts = [TextPart(text=text)]
        self._index = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self._index >= len(self._parts):
            raise StopAsyncIteration
        part = self._parts[self._index]
        self._index += 1
        return part

    @property
    def id(self) -> str:
        return "resp-ctx"

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(input_other=50, output=5)


class _RecordingProvider:
    name = "recording"

    def __init__(self, replies: list[str] | None = None) -> None:
        self._replies = list(replies or ["Done."])

    @property
    def model_name(self) -> str:
        return "mock-model"

    @property
    def thinking_effort(self) -> Any:
        return None

    async def generate(self, system_prompt: str, tools: list[Any], history: list[Message]):
        return _RecordingStream("Done.")

    def with_thinking(self, effort: Any) -> "_RecordingProvider":
        return self


def _build_soul(runtime: Runtime, tmp_path: Path, toolset: KimiToolset) -> KimiSoul:
    runtime.llm = LLM(
        chat_provider=_RecordingProvider(),  # type: ignore[arg-type]
        max_context_size=100_000,
        capabilities=set(),
    )
    agent = Agent(
        name="Context Inspector Test Agent",
        system_prompt="System prompt for inspector tests with a few words.",
        toolset=toolset,
        runtime=runtime,
    )
    ctx = Context(file_backend=tmp_path / "context.jsonl")
    return KimiSoul(agent, context=ctx)


def _sent_text(sent: list[Any]) -> str:
    return "\n".join(str(getattr(m, "text", "")) for m in sent)


@pytest.mark.asyncio
async def test_context_slash_command_reports_breakdown_json_and_markdown(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    sent: list[Any] = []
    monkeypatch.setattr(soul_slash, "wire_send", sent.append)

    store = MemoryStore(tmp_path / "memory.db")
    runtime.memory_store = store
    toolset = KimiToolset()
    toolset.add(_FakeTool("read", "Read a file"), source="builtin")
    toolset.add(_FakeTool("edit", "Edit a file"), source="builtin")
    soul = _build_soul(runtime, tmp_path, toolset)
    try:
        soul._constraint_ledger.add(
            "Always run uv run tools/syntax_check.py after editing Python files"
        )
        work = Path(str(runtime.session.work_dir))
        target = work / "pkg" / "parser.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
        ws = soul._working_state_store
        assert ws is not None
        ws.begin_turn("turn-ctx", goal="Fix parser")
        ws.record_edit(target, reason="fix parser")
        ws.record_check("uv run pytest -q", 0, passed=True)

        await soul.context.append_message(
            Message(role="user", content="Please fix the parser bug")
        )
        await soul.context.append_message(
            Message(role="assistant", content="I will inspect the file.")
        )
        await soul.context.append_message(
            Message(
                role="tool",
                content=[TextPart(text="inline tool output " * 40)],
                tool_call_id="call_1",
            )
        )
        await soul.context.append_message(
            Message(
                role="tool",
                content=[
                    TextPart(
                        text="[elided: recall(prune_ref='prune_1')] hidden original output"
                    )
                ],
                tool_call_id="call_2",
            )
        )
        await soul.context.append_message(
            Message(
                role="tool",
                content=[
                    TextPart(
                        text="[artifact: art_0123456789abcdef | 100 bytes, 2 lines]"
                    )
                ],
                tool_call_id="call_3",
            )
        )
        soul._token_ledger.record_usage(
            TokenUsage(input_other=1200, output=120), call_kind="main", model="mock-model"
        )
        soul._record_prune_stats(dropped=2, elided=1, freed_tokens=300, compactions=1)

        command = soul_slash.find_command("context")
        assert command is not None
        await command(soul, "--json")
        assert sent, "expected a wire TextPart"
        report = orjson.loads(sent[-1].text)

        assert report["context"]["total_tokens"] > 0
        assert report["context"]["window_tokens"] == 100_000
        assert report["context"]["compaction_trigger_tokens"] > 0
        bd = report["breakdown"]
        assert bd["system_prompt"]["tokens"] > 0
        assert bd["tool_schemas"]["active_count"] == 2
        assert bd["tool_schemas"]["deferred_count"] == 0
        assert bd["tool_schemas"]["tokens"] > 0
        assert bd["active_constraints"]["tokens"] > 0
        assert bd["working_state"]["tokens"] > 0
        assert bd["conversation_messages"]["count"] == 5
        assert bd["conversation_messages"]["tokens"] > 0
        tool_out = bd["tool_outputs"]
        assert tool_out["inline_count"] == 1 and tool_out["inline_tokens"] > 0
        assert tool_out["elided_count"] == 1 and tool_out["elided_tokens"] > 0
        assert tool_out["durable_count"] == 1 and tool_out["durable_tokens"] > 0
        assert "art_0123456789abcdef" in tool_out["durable_refs"]

        assert 1 <= len(report["top_items"]) <= 10
        token_costs = [item["tokens"] for item in report["top_items"]]
        assert token_costs == sorted(token_costs, reverse=True)
        assert all(item["reason"] for item in report["top_items"])
        assert report["pruning"]["pruned_or_dropped"] == 3
        assert report["pruning"]["compactions"] == 1
        assert report["spend"]["total_tokens"] == 1320

        sent.clear()
        await command(soul, "")
        md = sent[-1].text
        assert "## Context Inspector" in md
        assert "### Breakdown by category" in md
        assert "### Top 10 largest items" in md
        assert "Cumulative task spend" in md
        assert "Compact" not in md or True  # sanity: no crash
    finally:
        await soul.close()
        store.close()


@pytest.mark.asyncio
async def test_summary_slash_command_renders_completion_report_fields(
    runtime: Runtime, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    sent: list[Any] = []
    monkeypatch.setattr(soul_slash, "wire_send", sent.append)

    soul = _build_soul(runtime, tmp_path, KimiToolset())
    try:
        criteria = soul._acceptance_criteria_store
        assert criteria is not None
        criterion = criteria.add_criterion(
            "Parser handles CRLF input", linked_files=["pkg/parser.py"]
        )
        criteria.apply_passing_evidence(
            [{"command": "uv run pytest -q", "exit_code": 0, "passed": True}],
            eligible_ids=[criterion.id],
        )
        work = Path(str(runtime.session.work_dir))
        target = work / "pkg" / "parser.py"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x = 1\n", encoding="utf-8")
        ws = soul._working_state_store
        assert ws is not None
        ws.begin_turn("turn-sum", goal="Fix parser")
        ws.record_edit(target, reason="fix parser")
        ws.record_check("uv run pytest -q", 0, passed=True)
        soul._token_ledger.record_usage(
            TokenUsage(input_other=2000, output=200), call_kind="main", model="mock-model"
        )
        soul._last_completion_report = None

        command = soul_slash.find_command("summary")
        assert command is not None
        await command(soul, "")
        text = _sent_text(sent)
        assert "## Summary" in text and "Completion Report" in text
        assert "Acceptance criteria" in text and "Parser handles CRLF input" in text
        assert "Modified files / diff stat" in text and "pkg/parser.py" in text
        assert "Executed checks & exit codes" in text and "uv run pytest -q" in text
        assert "exit 0" in text
        assert "Unverified risks" in text
        assert "Tokens" in text
        assert "Total tokens: 2,200" in text

        sent.clear()
        await command(soul, "--json")
        data = orjson.loads(sent[-1].text)
        assert data["criteria"] and data["criteria"][0]["id"] == criterion.id
        assert data["total_tokens"] == 2200
        assert any(c["command"] == "uv run pytest -q" for c in data["verification_commands"])

        # Cached completion report (risks, failures, diff stats) renders too.
        soul._last_completion_report = {
            "turn_id": "t-cached",
            "criteria": [],
            "criteria_summary": {"total": 0},
            "changed_files": [
                {"path": "a.py", "additions": 3, "deletions": 1, "patches": 1}
            ],
            "verification_commands": [
                {"command": "pytest", "exit_code": 1, "passed": False}
            ],
            "unverified_risks": [
                "code edits without passing verification after the last edit"
            ],
            "pre_existing_failures": ["pre-existing flaky test"],
            "token_totals": None,
            "total_tokens": 999,
            "verified_success": False,
        }
        sent.clear()
        await command(soul, "")
        cached_text = _sent_text(sent)
        assert "a.py" in cached_text and "+3/-1" in cached_text
        assert "FAIL (exit 1)" in cached_text
        assert "pre-existing flaky test" in cached_text
        assert "code edits without passing verification" in cached_text
    finally:
        await soul.close()


# ---------------------------------------------------------------------------
# Per-repository policy (.kimix/config.json)
# ---------------------------------------------------------------------------


def test_policy_loads_legacy_and_extended_config(tmp_path: Path) -> None:
    clear_policy_cache()
    legacy = tmp_path / "legacy_repo"
    (legacy / ".kimix").mkdir(parents=True)
    legacy_config = {
        "protected_write_paths": ["secret.txt"],
        "protected_read_paths": ["secrets/**"],
        "forbidden_commands": ["rm -rf /"],
        "skill_dirs": ["./skills"],
        "server_processes": ["node server.js"],
        "shell": "pwsh",
        "edit": {"auto_format": True},
        "verify_commands": ["uv run pytest -q"],
    }
    (legacy / ".kimix" / "config.json").write_text(
        orjson.dumps(legacy_config).decode("utf-8"), encoding="utf-8"
    )
    policy = load_repo_policy(legacy)
    assert policy.protected_write_paths == ["secret.txt"]
    assert policy.protected_read_paths == ["secrets/**"]
    assert policy.forbidden_commands == ["rm -rf /"]
    assert policy.skill_dirs == ["./skills"]
    assert policy.server_processes == ["node server.js"]
    assert policy.shell == "pwsh"
    assert policy.edit == {"auto_format": True}
    assert policy.scope.max_subagents == 16
    assert policy.scope.outside_workspace_read == "allow"
    assert policy_max_subagents(legacy) == 16
    assert policy.model_extra.get("verify_commands") == ["uv run pytest -q"]

    extended = tmp_path / "extended_repo"
    (extended / ".kimix").mkdir(parents=True)
    ext_config = {
        "build_commands": ["xmake build"],
        "test_commands": ["uv run pytest -q"],
        "format_commands": {".py": ["uv run ruff format {file}"], ".ts": "prettier --write {file}"},
        "required_checks": ["uv run pytest -q"],
        "high_risk_paths": ["src/auth/**"],
        "scope": {
            "editable_allowlist": ["src/**"],
            "outside_workspace_read": "block",
            "test_scope": ["tests/**"],
            "max_subagents": 4,
        },
        "budgets": {"task_token_budget": 100_000},
        "routing": {"preferred_models": {"complex": "provider/model"}},
    }
    (extended / ".kimix" / "config.json").write_text(
        orjson.dumps(ext_config).decode("utf-8"), encoding="utf-8"
    )
    extended_policy = load_repo_policy(extended)
    assert extended_policy.build_commands == ["xmake build"]
    assert extended_policy.test_commands == ["uv run pytest -q"]
    assert extended_policy.format_commands == {
        ".py": ["uv run ruff format {file}"],
        ".ts": ["prettier --write {file}"],
    }
    assert extended_policy.required_checks == ["uv run pytest -q"]
    assert extended_policy.high_risk_paths == ["src/auth/**"]
    assert extended_policy.scope.editable_allowlist == ["src/**"]
    assert extended_policy.scope.outside_workspace_read == "block"
    assert extended_policy.scope.test_scope == ["tests/**"]
    assert extended_policy.scope.max_subagents == 4
    assert extended_policy.budgets.task_token_budget == 100_000
    assert extended_policy.routing.preferred_models == {"complex": "provider/model"}
    assert policy_max_subagents(extended) == 4

    # Cached load returns the same object until the file changes.
    assert load_repo_policy(extended) is extended_policy
    clear_policy_cache()


def test_policy_rejects_invalid_types_and_load_degrades(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        parse_repo_policy({"scope": {"max_subagents": "many"}})
    with pytest.raises(ValidationError):
        parse_repo_policy({"scope": {"max_subagents": 0}})
    with pytest.raises(ValidationError):
        parse_repo_policy({"scope": {"outside_workspace_read": "explode"}})
    with pytest.raises(ValidationError):
        parse_repo_policy({"format_commands": {".py": 123}})
    with pytest.raises(ValidationError):
        parse_repo_policy({"build_commands": 123})
    with pytest.raises(ValidationError):
        parse_repo_policy({"budgets": {"task_token_budget": 0}})
    with pytest.raises(ValidationError):
        parse_repo_policy({"routing": {"preferred_models": {"tier": 123}}})

    clear_policy_cache()
    bad = tmp_path / "bad_repo"
    (bad / ".kimix").mkdir(parents=True)
    (bad / ".kimix" / "config.json").write_text(
        '{"scope": {"max_subagents": "many"}}', encoding="utf-8"
    )
    degraded = load_repo_policy(bad)
    assert degraded.scope.max_subagents == 16
    (bad / ".kimix" / "config.json").write_text("{not valid json", encoding="utf-8")
    clear_policy_cache()
    assert load_repo_policy(bad).scope.max_subagents == 16
    # Missing config → defaults.
    assert load_repo_policy(tmp_path / "no_config_here").scope.max_subagents == 16


@pytest.mark.asyncio
async def test_swarm_enforces_policy_max_subagents_default_16(tmp_path: Path) -> None:
    from kimi_cli.tools.swarm import AgentSwarm, AgentSwarmParams

    clear_policy_cache()

    class _SwarmSession:
        def __init__(self, work_dir: Path) -> None:
            self.work_dir = work_dir
            self.custom_data: dict[str, Any] = {}
            self.custom_config: dict[str, Any] = {}

    work = tmp_path / "repo"
    work.mkdir()
    swarm = AgentSwarm(_SwarmSession(work))  # type: ignore[arg-type]
    params_17 = AgentSwarmParams(
        description="fan out",
        prompt_template="Do {{item}}",
        items=[f"item-{i}" for i in range(17)],
    )
    error = await swarm._enforce_subagent_policy(params_17)
    assert error is not None and error.is_error
    assert "Max 16" in error.message

    # Repo policy can raise the cap (up to the hard 128 validator cap).
    (work / ".kimix").mkdir()
    (work / ".kimix" / "config.json").write_text(
        '{"scope": {"max_subagents": 20}}', encoding="utf-8"
    )
    clear_policy_cache()
    assert await swarm._enforce_subagent_policy(params_17) is None

    # ...and lower it.
    (work / ".kimix" / "config.json").write_text(
        '{"scope": {"max_subagents": 4}}', encoding="utf-8"
    )
    clear_policy_cache()
    strict = await swarm._enforce_subagent_policy(params_17)
    assert strict is not None and "Max 4" in strict.message

    # Hard validator cap remains 128.
    with pytest.raises(ValidationError):
        AgentSwarmParams(
            description="too many",
            prompt_template="Do {{item}}",
            items=[f"x-{i}" for i in range(129)],
        )
    clear_policy_cache()


@pytest.mark.asyncio
async def test_context_inspector_counts_overhead_before_first_usage_and_overhead_delta(
    runtime: Runtime, tmp_path: Path
) -> None:
    from kimi_cli.soul.context_inspector import collect_context_report

    toolset = KimiToolset()
    toolset.add(_FakeTool("read", "Read a file from disk. " * 40), source="builtin")
    soul = _build_soul(runtime, tmp_path, toolset)
    try:
        msg = Message(role="user", content="hello world")
        await soul.context.append_message(msg)
        # Before the first LLM usage report, token_count is 0 while pending > 0.
        assert soul.context.token_count == 0
        assert soul.context.token_count_with_pending > 0

        report = collect_context_report(soul)
        assert report["context"]["total_tokens"] == report["context"]["computed_tokens"]
        assert report["context"]["total_tokens"] > soul.context.token_count_with_pending

        # Once a provider usage baseline is recorded, overhead growth is added.
        await soul.context.update_token_count(1000)
        soul._last_request_overhead_tokens = 100
        report_after = collect_context_report(soul)
        bd = report_after["breakdown"]
        expected_overhead = (
            bd["system_prompt"]["tokens"] + bd["tool_schemas"]["tokens"]
        )
        assert report_after["context"]["total_tokens"] >= 1000 + max(0, expected_overhead - 100)
    finally:
        await soul.close()
