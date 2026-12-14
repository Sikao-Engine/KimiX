"""Budget guard for the text every request pays for: the system prompt and the
wire-visible tool descriptions.

Both travel with each turn, so their size is a permanent context cost. The
concision refactor cut them roughly in half; these tests pin the new budget so
the text cannot creep back, and keep the *contract* a shortened description must
still carry (tool names, error codes, and the pinned phrases other suites
assert on).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from kimix.utils import system_prompt as sp

TOOLS_DIR = (
    Path(__file__).resolve().parents[2] / "kimi-cli" / "src" / "kimi_cli" / "tools"
)


def _prompt(role: sp.SystemPromptType, work_dir: Path, **kwargs) -> str:
    prompt_func = sp.get_system_prompt(
        work_dir=work_dir,
        agent_role=role,
        max_system_prompt_tokens=10_000,
        **kwargs,
    )
    runtime = SimpleNamespace(
        builtin_args=SimpleNamespace(
            KIMI_WORK_DIR=work_dir, KIMI_SKILLS="", KIMI_OS="Windows"
        ),
        session=SimpleNamespace(dir=work_dir, id="budget", custom_data={}),
    )
    return prompt_func(runtime)


class TestSystemPromptBudget:
    def test_templates_stay_compact(self):
        total = sum(len(template) for template in sp._TEMPLATES.values())
        assert total <= 4_200, f"system prompt templates grew to {total} chars"

    def test_every_role_prompt_is_small(self, tmp_path: Path):
        budgets = {
            sp.SystemPromptType.Worker: 900,
            sp.SystemPromptType.TodoMaker: 450,
            sp.SystemPromptType.Thinker: 1_000,
            sp.SystemPromptType.TrivialSubAgent: 1_150,
            sp.SystemPromptType.Reader: 900,
            sp.SystemPromptType.BrowserUse: 900,
            sp.SystemPromptType.Supervisor: 750,
            sp.SystemPromptType.Student: 2_100,
            sp.SystemPromptType.SwarmLeader: 550,
        }
        for role, budget in budgets.items():
            prompt = _prompt(role, tmp_path)
            assert len(prompt) <= budget, f"{role.name} prompt = {len(prompt)} chars"


class TestToolDescriptionBudget:
    def test_heavy_tool_descriptions_stay_compact(self):
        from kimi_cli.tools.browser_use import BrowserUse
        from kimi_cli.tools.computer_use import ComputerUse
        from kimi_cli.tools.subagent import Agent, AgentClose, AgentList
        from kimi_cli.tools.todo import _TODOLIST_DESCRIPTION

        budgets = {
            "browser_use": (BrowserUse.description, 2_000),
            "computer_use": (ComputerUse.description, 1_300),
            "subagent": (Agent.description, 800),
            "list_agents": (AgentList.description, 460),
            "interrupt_agent": (AgentClose.description, 500),
            "todo_list": (_TODOLIST_DESCRIPTION, 1_000),
        }
        for name, (description, budget) in budgets.items():
            assert len(description) <= budget, f"{name} = {len(description)} chars"

    def test_description_files_stay_compact(self):
        budgets = {
            "file/read.md": 1_800,
            "file/read_media.md": 1_600,
            "file/write.md": 900,
            "file/glob.md": 400,
            "agent/description.md": 600,
            "ask_user/description.md": 400,
        }
        for name, budget in budgets.items():
            text = (TOOLS_DIR / name).read_text(encoding="utf-8")
            assert len(text) <= budget, f"{name} = {len(text)} chars"

    def test_descriptions_keep_their_contract(self):
        """A short description still has to name the facts callers rely on."""
        from kimi_cli.tools.browser_use import BrowserUse
        from kimi_cli.tools.computer_use import ComputerUse
        from kimi_cli.tools.subagent import Agent
        from kimi_cli.tools.todo import _TODOLIST_DESCRIPTION

        browser = BrowserUse.description
        for marker in (
            "snapshot",
            "element_not_found",
            "snapshot_required",
            "stale_element",
            "not against the user's intended text",
            "truncated:true means the",
            "wait_until to wait out the navigation they trigger",
        ):
            assert marker in browser, marker

        desktop = ComputerUse.description
        for marker in (
            "capture(mode='som')",
            "no_interactive_desktop",
            "do not retry foreground delivery in that session",
            "app='screen', which requires imaging in every mode",
            "list_apps only groups the same visible windows",
        ):
            assert marker in desktop, marker

        assert "temp_<session_id>.md" in Agent.description
        assert "close_session: false" in Agent.description

        for cue in ("`title`", "mode='merge'", "on_conflict", "`parent`", "`todos`"):
            assert cue in _TODOLIST_DESCRIPTION, cue

    def test_no_description_is_empty_or_truncated(self):
        from kimi_cli.tools.browser_use import BrowserUse
        from kimi_cli.tools.computer_use import ComputerUse
        from kimi_cli.tools.subagent import Agent
        from kimi_cli.tools.todo import _TODOLIST_DESCRIPTION

        for description in (
            BrowserUse.description,
            ComputerUse.description,
            Agent.description,
            _TODOLIST_DESCRIPTION,
        ):
            assert description.strip()
            assert description.rstrip().endswith((".", "!", "?"))
