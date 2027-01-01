"""Workflow guidance is ON by default (soft prompt text) and opt-out via flag."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from kimix.utils.system_prompt import (
    SystemPromptCallback,
    SystemPromptType,
    get_system_prompt,
)


def _make_runtime(
    work_dir: Path, *, guidance: bool = False, tool_guidance: bool = True
) -> SimpleNamespace:
    builtin_args = SimpleNamespace(
        KIMI_WORK_DIR=work_dir,
        KIMI_SKILLS="",
        KIMI_OS="Windows",
    )
    session = SimpleNamespace(dir=work_dir, id="test-session", custom_data={})
    config = SimpleNamespace(
        loop_control=SimpleNamespace(
            worker_guidance_enabled=guidance,
            tool_guidance_enabled=tool_guidance,
        )
    )
    return SimpleNamespace(builtin_args=builtin_args, session=session, config=config)


@pytest.mark.parametrize("role", list(SystemPromptType))
@pytest.mark.parametrize("yolo", [False, True])
@pytest.mark.parametrize("weaker_provider", [False, True])
def test_all_roles_require_opt_in_for_anti_repetition(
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
    assert "Don't repeat yourself." not in prompt
    if role is SystemPromptType.Worker:
        assert "Persist until done" not in prompt
        assert "Verify with tests" not in prompt
        assert "Once a targeted test passes" not in prompt
        assert "never ask" not in prompt
        assert "tool_search(exact_name=...)" in prompt
        assert "Deferred tools (`python`" not in prompt
    assert "- Don't repeat yourself." in prompt_func(_make_runtime(tmp_path, guidance=True))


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
    prompt = prompt_func(_make_runtime(tmp_path, guidance=True))
    assert "Custom role rule." in prompt
    assert "Don't repeat yourself." in prompt


def test_tool_guidance_flag_is_independent_and_keeps_no_repeat_pins(tmp_path: Path) -> None:
    # Each session gets its own prompt factory (guidance is cached per factory).
    tg_on_fn = get_system_prompt(
        work_dir=tmp_path,
        agent_role=SystemPromptType.Worker,
        max_system_prompt_tokens=10_000,
    )
    # worker_guidance off, tool_guidance on: guidance renders without any of the
    # worker_guidance-gated workflow/no-repeat strings, keeping tool_search hint.
    p_tg_only = tg_on_fn(_make_runtime(tmp_path, guidance=False, tool_guidance=True))
    assert "# Tool guidance" in p_tg_only
    assert "tool_search(exact_name=...)" in p_tg_only
    for forbidden in (
        "Don't repeat yourself.",
        "Persist until done",
        "Verify with tests",
        "Once a targeted test passes",
        "never ask",
    ):
        assert forbidden not in p_tg_only

    # Both off: legacy sp_worker_tools anchor remains, no Tool guidance header.
    tg_off_fn = get_system_prompt(
        work_dir=tmp_path,
        agent_role=SystemPromptType.Worker,
        max_system_prompt_tokens=10_000,
    )
    p_off = tg_off_fn(_make_runtime(tmp_path, guidance=False, tool_guidance=False))
    assert "# Tool guidance" not in p_off
    assert "tool_search(exact_name=...)" in p_off
