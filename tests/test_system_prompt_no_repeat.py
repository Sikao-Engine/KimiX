"""Every role's system prompt carries the anti-repetition clause."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kimix.utils.system_prompt import (
    SystemPromptCallback,
    SystemPromptType,
    get_system_prompt,
)


def _make_runtime(work_dir: Path) -> SimpleNamespace:
    builtin_args = SimpleNamespace(
        KIMI_WORK_DIR=work_dir,
        KIMI_SKILLS="",
        KIMI_OS="Windows",
    )
    session = SimpleNamespace(dir=work_dir, id="test-session", custom_data={})
    return SimpleNamespace(builtin_args=builtin_args, session=session)


@pytest.mark.parametrize("role", list(SystemPromptType))
@pytest.mark.parametrize("yolo", [False, True])
@pytest.mark.parametrize("weaker_provider", [False, True])
def test_all_roles_include_dont_repeat_yourself(
    tmp_path: Path, role: SystemPromptType, yolo: bool, weaker_provider: bool
) -> None:
    prompt_func = get_system_prompt(
        work_dir=tmp_path,
        agent_role=role,
        max_system_prompt_tokens=10_000,
        yolo=yolo,
        weaker_provider=weaker_provider,
    )
    prompt = prompt_func(_make_runtime(tmp_path))
    assert "- Don't repeat yourself." in prompt


def test_no_repeat_clause_survives_role_callback(tmp_path: Path) -> None:
    def _add_rule(_role: SystemPromptType, items: list[str]) -> None:
        items.append("Custom role rule.")

    callback = SystemPromptCallback()
    callback.role_callback = _add_rule
    prompt_func = get_system_prompt(
        work_dir=tmp_path,
        agent_role=SystemPromptType.Worker,
        extra_system_prompt=callback,
        max_system_prompt_tokens=10_000,
    )
    prompt = prompt_func(_make_runtime(tmp_path))
    assert "Custom role rule." in prompt
    assert "Don't repeat yourself." in prompt
