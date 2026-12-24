"""Tests for the ``SystemPromptType.Student`` system prompt.

The supervisor workflow's second step is a *supervised Student*, not a
sub-agent: ``kimix.utils.supervisor`` creates its session with
``SystemPromptType.Student`` and the full worker manifest
(``agent_worker.json``).
These tests pin the prompt contract:

- it names the supervised implementation role and carries the generic
  implementation/handoff instructions migrated out of the old turn prompt;
- it tells the weaker model to call ``ask`` when uncertain — unconditionally,
  even when the provider is identical to the supervisor's;
- it keeps the worker conventions (PID, AGENTS.md, skills) and lets the Student
  track its own ``todo_list`` and delegate through ``subagent``, while staying
  free of the contradictory Sub-Agent, Trivial and ``Yolo: never ask`` clauses.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kimix.utils.system_prompt import SystemPromptType, get_system_prompt


def _make_runtime(work_dir: Path, skills: str = "") -> SimpleNamespace:
    builtin_args = SimpleNamespace(
        KIMI_WORK_DIR=work_dir,
        KIMI_SKILLS=skills,
        KIMI_OS="Windows",
    )
    session = SimpleNamespace(dir=work_dir, id="test-session", custom_data={})
    return SimpleNamespace(builtin_args=builtin_args, session=session)


def _student_prompt(
    work_dir: Path, *, yolo: bool | None = None, weaker_provider: bool = False
) -> str:
    prompt_func = get_system_prompt(
        work_dir=work_dir,
        agent_role=SystemPromptType.Student,
        max_system_prompt_tokens=10_000,
        yolo=yolo,
        weaker_provider=weaker_provider,
    )
    return prompt_func(_make_runtime(work_dir))


class TestStudentRoleIdentity:
    def test_role_line_declares_a_supervised_student(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        assert "Supervised implementation Student" in prompt
        assert "supervisor" in prompt

    def test_is_append_only_after_browser_use(self):
        assert SystemPromptType.Student.value == 8
        assert SystemPromptType.BrowserUse.value == 7

    def test_uses_worker_tool_conventions(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        # rtk is opt-in: the default conventions must not advertise it.
        assert "rtk <tool>" not in prompt
        assert "`wait_for_pattern`" in prompt

    def test_states_the_current_process_id(self, tmp_path: Path):
        import os

        prompt = _student_prompt(tmp_path)
        assert f"PID {os.getpid()}" in prompt
        assert "never stop your own process" in prompt.lower()


class TestStudentImplementationInstructions:
    @pytest.mark.parametrize(
        "marker",
        [
            "independent implementation session and context",
            "Implement the plan in the workspace end to end",
            "Read every plan document",
            "Reconcile the plan with the repo and the original request",
            "avoid unrelated edits",
            "hand the supervisor a factual report",
            "every changed file and what changed",
            "verification commands and outcomes",
            "anything unverified, failing, blocked, assumed, or incomplete",
            "Never claim success from inspection alone",
        ],
    )
    def test_carries_the_migrated_handoff_instructions(
        self, tmp_path: Path, marker: str
    ):
        assert marker in _student_prompt(tmp_path)

    def test_tracks_its_own_todo_list(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        assert "Track with todo_* tools." in prompt
        assert "Never use `todo_list`" not in prompt
        assert "the supervisor owns task tracking" not in prompt

    def test_tells_student_it_may_delegate_via_subagent(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        assert "`todo_list` to track plan steps" in prompt
        assert "`subagent`" in prompt
        assert "you still own and verify the result" in prompt

    def test_pins_the_worker_manifest(self):
        from kimix.utils.system_prompt import AGENT_TYPE_MANIFESTS

        assert AGENT_TYPE_MANIFESTS[SystemPromptType.Student] == "agent_worker.json"


class TestStudentAskGuidance:
    def test_tells_the_weaker_model_to_ask_instead_of_guessing(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        assert "You are a weaker model than the supervisor" in prompt
        assert "`ask`" in prompt
        assert "do not guess" in prompt

    @pytest.mark.parametrize("weaker_provider", [False, True])
    def test_ask_rule_is_unconditional(
        self, tmp_path: Path, weaker_provider: bool
    ):
        prompt = _student_prompt(tmp_path, weaker_provider=weaker_provider)
        assert "You are a weaker model than the supervisor" in prompt
        assert "do not guess" in prompt

    def test_weaker_provider_warning_is_only_extra(self, tmp_path: Path):
        assert "give up early" not in _student_prompt(tmp_path)
        assert "give up early" in _student_prompt(tmp_path, weaker_provider=True)


class TestStudentHasNoContradictoryClauses:
    @pytest.mark.parametrize("yolo", [True, False, None])
    def test_never_gets_the_yolo_never_ask_clause(self, tmp_path: Path, yolo: bool | None):
        prompt = _student_prompt(tmp_path, yolo=yolo)
        assert "Yolo" not in prompt
        assert "never ask" not in prompt

    def test_never_gets_the_sub_agent_clause(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        assert "Sub-Agent:" not in prompt
        assert "the parent sees only your result" not in prompt

    def test_never_gets_the_trivial_final_question_clause(self, tmp_path: Path):
        assert "final output the question" not in _student_prompt(tmp_path)

    def test_no_unsubstituted_placeholders(self, tmp_path: Path):
        prompt = _student_prompt(tmp_path)
        for placeholder in (
            "{TOOL_CONVENTIONS}",
            "{AGENT_ROLE}",
            "{NUMBERED}",
            "{AGENTS_MD}",
            "{SKILLS}",
            "{PID}",
        ):
            assert placeholder not in prompt

    def test_agents_md_and_skills_are_injected(self, tmp_path: Path):
        (tmp_path / "AGENTS.md").write_text("AGENTS-RULES", encoding="utf-8")
        prompt_func = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Student,
            max_system_prompt_tokens=10_000,
        )
        prompt = prompt_func(_make_runtime(tmp_path, skills="some-skill-doc"))
        assert "AGENTS-RULES" in prompt
        assert "some-skill-doc" in prompt


class TestImplementationTurnPrompt:
    """The turn prompt keeps only dynamic material, not a second role block."""

    PLAN_DIRECTORY = Path(".kimix_cache") / "spvs_demo" / "plan"

    def _prompt(self, *, retry: bool) -> str:
        from kimix.utils.supervisor import _implementation_prompt

        return _implementation_prompt(
            "implement the feature", self.PLAN_DIRECTORY, retry
        )

    def test_carries_plan_directory_and_request(self):
        prompt = self._prompt(retry=False)
        assert str(self.PLAN_DIRECTORY.resolve()) in prompt
        assert "<user_request>\nimplement the feature\n</user_request>" in prompt
        assert "<plan_directory>" in prompt

    def test_carries_the_retry_recovery_text(self):
        assert "previous implementation attempt" in self._prompt(retry=True)
        assert "previous implementation attempt" not in self._prompt(retry=False)

    def test_does_not_duplicate_the_student_role_block(self):
        prompt = self._prompt(retry=True)
        assert "implementation subagent" not in prompt
        assert "Supervised implementation Student" not in prompt
        assert "Completed work and intentional plan deviations" not in prompt
        assert "Never claim success from inspection alone" not in prompt
