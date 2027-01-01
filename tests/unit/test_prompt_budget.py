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


def _prompt(
    role: sp.SystemPromptType,
    work_dir: Path,
    *,
    worker_guidance: bool = False,
    tool_guidance: bool = False,
    **kwargs,
) -> str:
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
        config=SimpleNamespace(
            loop_control=SimpleNamespace(
                worker_guidance_enabled=worker_guidance,
                tool_guidance_enabled=tool_guidance,
            )
        ),
    )
    return prompt_func(runtime)


class TestSystemPromptBudget:
    def test_templates_stay_compact(self):
        # Base templates only: dynamic '# Tool guidance' is built outside
        # _TEMPLATES (build_tool_guidance) and budgeted on Worker below.
        total = sum(len(template) for template in sp._TEMPLATES.values())
        assert total <= 5_900, f"system prompt templates grew to {total} chars"

    def test_every_role_prompt_is_small(self, tmp_path: Path):
        # Non-Worker roles never receive '# Tool guidance' and keep their exact
        # original tight caps (checked with worker_guidance off so the separate
        # sp_worker_core workflow block does not skew role-template budgets).
        non_worker_budgets = {
            sp.SystemPromptType.TodoMaker: 450,
            sp.SystemPromptType.Thinker: 2_100,
            sp.SystemPromptType.TrivialSubAgent: 2_200,
            sp.SystemPromptType.Reader: 900,
            sp.SystemPromptType.BrowserUse: 950,
            sp.SystemPromptType.Supervisor: 750,
            sp.SystemPromptType.Student: 2_950,
            sp.SystemPromptType.SwarmLeader: 650,
        }
        for role, budget in non_worker_budgets.items():
            for tool_guidance in (False, True):
                prompt = _prompt(
                    role, tmp_path, worker_guidance=False, tool_guidance=tool_guidance
                )
                assert len(prompt) <= budget, f"{role.name} prompt = {len(prompt)} chars"
                assert "# Tool guidance" not in prompt
        # Legacy Worker prompt without either guidance block stays under its
        # original tight cap too.
        legacy = _prompt(
            sp.SystemPromptType.Worker, tmp_path, worker_guidance=False, tool_guidance=False
        )
        assert len(legacy) <= 1_950

    def test_worker_guidance_combination_budgets(self, tmp_path: Path):
        cases = [
            # (worker_guidance, tool_guidance, char budget, max tokens)
            (True, False, 2_500, 700),    # sp_worker_core only
            (False, True, 1_900, 500),    # pure Tool guidance ablation arm
            (True, True, 3_900, 1_000),   # both default-on blocks
        ]
        from kimi_cli.utils.tokens import count_tokens

        for wg, tg, char_budget, tok_budget in cases:
            prompt = _prompt(
                sp.SystemPromptType.Worker,
                tmp_path,
                worker_guidance=wg,
                tool_guidance=tg,
            )
            assert len(prompt) <= char_budget, (
                f"Worker wg={wg} tg={tg} = {len(prompt)} chars (> {char_budget})"
            )
            assert count_tokens(prompt) <= tok_budget
            assert ("# Tool guidance" in prompt) is tg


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
            "file/read.md": 1_480,
            "file/read_media.md": 1_450,
            "file/write.md": 900,
                "agent/description.md": 600,
            "ask_user/description.md": 400,
        }
        for name, budget in budgets.items():
            text = (TOOLS_DIR / name).read_text(encoding="utf-8")
            assert len(text) <= budget, f"{name} = {len(text)} chars"


class TestPromptCuts:
    """Guards for the token-thinning cuts (skills cap, AGENTS.md pointer gate)."""

    def test_skill_catalog_defaults_are_thin(self):
        from kimi_cli.config import LoopControl
        from kimi_cli.skill import (
            DEFAULT_SKILL_CATALOG_MAX_TOKENS,
            DEFAULT_SKILL_DESCRIPTION_MAX_CHARS,
            compute_skill_catalog_budget,
        )

        assert DEFAULT_SKILL_CATALOG_MAX_TOKENS == 1_200
        assert DEFAULT_SKILL_DESCRIPTION_MAX_CHARS == 120
        assert compute_skill_catalog_budget(500_000) == 1_200
        lc = LoopControl()
        assert lc.skill_catalog_max_tokens == 1_200
        assert lc.skill_description_max_chars == 120

    def test_agents_md_gate_folds_to_read_hint(self, tmp_path: Path):
        assert sp._AGENT_MD_MAX_BYTES <= 1_536
        content = "AGENTS-BODY-" * 200  # ~2.4 KB: over the gate, under old 4 KB
        (tmp_path / "AGENTS.md").write_text(content, encoding="utf-8")
        prompt = _prompt(sp.SystemPromptType.Worker, tmp_path)
        assert content not in prompt
        assert "Read AGENTS.md before work." in prompt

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
