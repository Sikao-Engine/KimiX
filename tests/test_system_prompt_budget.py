"""Tests for system prompt bloat guard (Phase 5)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kimix.utils.system_prompt import get_system_prompt, SystemPromptType


def _make_runtime(tmp_path: Path, custom_data: dict[str, Any] | None = None) -> SimpleNamespace:
    builtin_args = SimpleNamespace(
        KIMI_WORK_DIR=tmp_path,
        KIMI_SKILLS="",
        KIMI_OS="Windows",
    )
    session = SimpleNamespace(
        dir=tmp_path,
        id="test-session",
        custom_data=custom_data or {},
    )
    return SimpleNamespace(
        builtin_args=builtin_args,
        session=session,
    )


class TestSystemPromptBudget:
    """Test that system prompt respects max_system_prompt_tokens."""

    def test_prompt_under_budget(self, tmp_path: Path):
        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Worker,
            max_system_prompt_tokens=10_000,
        )
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime)
        from kimi_cli.utils.tokens import count_tokens
        assert count_tokens(prompt) <= 10_000

    def test_prompt_over_budget_truncates_steps(self, tmp_path: Path):
        steps_dir = tmp_path / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        steps = []
        for i in range(300):
            steps.append({
                "seq": i,
                "time": f"2024-01-01T00:00:00+00:00",
                "brief": f"brief {i}",
                "step": f"step text {i} " * 50,
                "result": f"result {i}",
                "files": [],
            })
        (steps_dir / "test-session.json").write_text(json.dumps(steps), encoding="utf-8")

        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Worker,
            max_system_prompt_tokens=2_000,
        )
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime, is_compacting=True)
        from kimi_cli.utils.tokens import count_tokens
        assert count_tokens(prompt) <= 2_000

    def test_agents_md_dropped_when_over_budget(self, tmp_path: Path):
        agents_md = tmp_path / "AGENTS.md"
        # Stay under the per-file gate (1536 B) so the *token* budget is what
        # forces the drop to the short pointer form.
        agents_md.write_text("x" * 1_400, encoding="utf-8")

        steps_dir = tmp_path / "steps"
        steps_dir.mkdir(parents=True, exist_ok=True)
        # Create many large steps to blow past the token budget
        steps = []
        for i in range(200):
            steps.append({
                "seq": i,
                "time": "t",
                "brief": "b" * 200,
                "step": "s" * 1000,
                "result": "r" * 1000,
                "files": [],
            })
        (steps_dir / "test-session.json").write_text(json.dumps(steps), encoding="utf-8")

        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Worker,
            # The base Worker prompt is ≈190 tokens; the 1.4 KB AGENTS.md
            # (≈350 tokens) is still over this 250-token budget and must be
            # dropped to the short pointer form.
            max_system_prompt_tokens=250,
        )
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime, is_compacting=True)
        from kimi_cli.utils.tokens import count_tokens
        assert count_tokens(prompt) <= 1_000
        # AGENTS.md should be dropped to the short form
        assert "Read AGENTS.md before work." in prompt

    def test_default_budget_is_4000(self, tmp_path: Path):
        prompt_func = get_system_prompt(work_dir=tmp_path, agent_role=SystemPromptType.Worker)
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime)
        from kimi_cli.utils.tokens import count_tokens
        assert count_tokens(prompt) <= 4_000

    @pytest.mark.parametrize("tool_guidance", [False, True])
    def test_tool_guidance_flag_stays_within_token_budget(
        self, tmp_path: Path, tool_guidance: bool
    ):
        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Worker,
            max_system_prompt_tokens=2_000,
        )
        runtime = _make_runtime(tmp_path)
        runtime.config = SimpleNamespace(
            loop_control=SimpleNamespace(
                worker_guidance_enabled=True,
                tool_guidance_enabled=tool_guidance,
            )
        )
        prompt = prompt_func(runtime)
        from kimi_cli.utils.tokens import count_tokens

        assert ("# Tool guidance" in prompt) is tool_guidance
        assert count_tokens(prompt) <= 2_000


class TestSubAgentPrompt:
    """Sub-agent prompt includes the sub-agent clauses; the worker prompt does not."""

    def test_trivial_subagent_prompt_has_subagent_clause(self, tmp_path: Path):
        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.TrivialSubAgent,
            max_system_prompt_tokens=10_000,
        )
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime)
        assert "self-contained final result" in prompt
        assert "resuming your session" in prompt

    def test_worker_prompt_has_no_subagent_clause(self, tmp_path: Path):
        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Worker,
            max_system_prompt_tokens=10_000,
        )
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime)
        assert "self-contained final result" not in prompt

    @pytest.mark.parametrize(
        "role",
        [
            SystemPromptType.Worker,
            SystemPromptType.TrivialSubAgent,
            SystemPromptType.Supervisor,
            SystemPromptType.Student,
        ],
    )
    def test_prompt_does_not_mention_todo_tools(self, tmp_path: Path, role):
        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=role,
            max_system_prompt_tokens=10_000,
        )
        runtime = _make_runtime(tmp_path)
        prompt = prompt_func(runtime)
        assert "todo_list" not in prompt
        assert "todo_*" not in prompt


class TestSubAgentToolList:
    """The sub-agent agent file must not expose any todo tool."""

    def test_agent_subagent_json_has_no_todo_tool(self):
        import kimix.base as base
        agent_file = base._default_agent_file_dir / "agent_subagent.json"
        data = json.loads(agent_file.read_text(encoding="utf-8"))
        tools = data["agent"]["tools"]
        assert all("todo" not in t for t in tools)
