"""Unit tests for Wave 2B: PrefixFreezeWindow, SkillUsageStore & budgeted skill catalog."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from kaos.path import KaosPath
from kosong.tooling import Tool

from kimi_cli.skill import (
    Skill,
    compute_skill_catalog_budget,
    format_skills_for_prompt,
)
from kimi_cli.skill.usage import HALF_LIFE_SECONDS, SkillUsageStore, decay_factor
from kimi_cli.soul.prefix_freeze import PrefixFreezeWindow
from kimi_cli.tools.skill import Params as SkillParams
from kimi_cli.tools.skill import SkillTool
from kimi_cli.utils.tokens import count_tokens


def _tool(name: str, desc: str = "desc") -> Tool:
    return Tool(
        name=name,
        description=desc,
        parameters={"type": "object", "properties": {}},
    )


def _skill(name: str, desc: str = "A helpful skill", scope: str = "user") -> Skill:
    p = KaosPath(f"/tmp/skills/{name}")
    return Skill(
        name=name,
        description=desc,
        dir=p,
        skill_md_file=p / "SKILL.md",
        scope=scope,  # type: ignore[arg-type]
    )


def test_prefix_freeze_window_keeps_prefix_byte_identical_until_reset() -> None:
    window = PrefixFreezeWindow(enabled=True)
    t1 = _tool("read_file", "Read a file")
    t2 = _tool("write_file", "Write a file")
    t3 = _tool("mcp__srv__search", "Search remotely")

    prompt_1, tools_1 = window.get_frozen("System prompt v1", [t1, t2])
    hash_1 = window.prefix_hash
    assert hash_1 is not None
    assert [t.name for t in tools_1] == ["read_file", "write_file"]

    # Mid-window mutations: new tool added, prompt changed, tool hidden
    window.record_tool_mutation("add", "mcp__srv__search")
    window.record_tool_mutation("hide", "write_file")
    window.record_skill_change("added: deploy")

    prompt_2, tools_2 = window.get_frozen("System prompt v2 (mutated)", [t1, t3])
    assert prompt_2 == prompt_1 == "System prompt v1"
    assert [t.name for t in tools_2] == ["read_file", "write_file"]
    assert window.prefix_hash == hash_1

    # Pending notices describe the mid-window deltas for trailing injection
    notice_text = window.format_pending_notices()
    assert notice_text is not None
    assert "mcp__srv__search" in notice_text
    assert "write_file" in notice_text
    assert "deploy" in notice_text
    assert not window.has_pending_notices()

    # Deliberate reset (e.g. compaction swap) starts a new frozen window
    window.reset(reason="compaction")
    assert not window.is_frozen
    prompt_3, tools_3 = window.get_frozen("System prompt v2 (mutated)", [t1, t3])
    assert prompt_3 == "System prompt v2 (mutated)"
    assert [t.name for t in tools_3] == ["read_file", "mcp__srv__search"]
    assert window.prefix_hash != hash_1
    assert window.window_id == 2


def test_skill_usage_store_exponential_decay_and_atomic_persistence(tmp_path: Path) -> None:
    path = tmp_path / "skill_usage.json"
    store = SkillUsageStore(path)

    t0 = 1_700_000_000.0
    assert store.record_use("alpha", now=t0) == pytest.approx(1.0)
    assert store.record_use("alpha", now=t0) == pytest.approx(2.0)

    # After 1 half-life (30 days), score decays by exactly 50%
    t1 = t0 + HALF_LIFE_SECONDS
    assert decay_factor(HALF_LIFE_SECONDS) == pytest.approx(0.5)
    assert store.score("alpha", now=t1) == pytest.approx(1.0)

    # Recording a new use after 30 days gives 1.0 + 1.0 = 2.0
    assert store.record_use("alpha", now=t1) == pytest.approx(2.0)

    # Reload from disk preserves values
    reloaded = SkillUsageStore(path)
    assert reloaded.score("alpha", now=t1) == pytest.approx(2.0)
    assert reloaded.score("alpha", now=t1 + HALF_LIFE_SECONDS) == pytest.approx(1.0)


def test_format_skills_for_prompt_caps_description_and_budget() -> None:
    assert compute_skill_catalog_budget(100_000) == 2_000
    assert compute_skill_catalog_budget(500_000) == 5_000

    # Individual frontmatter description is capped at 1,024 chars
    huge_desc = "x" * 2_500
    rendered_single = format_skills_for_prompt([_skill("verbose", huge_desc)])
    desc_line = [ln for ln in rendered_single.splitlines() if "Description:" in ln][0]
    assert len(desc_line) <= 1_050
    assert desc_line.endswith("…")

    # Large catalog with tight budget ranks high-usage skills with full descriptions
    # and overflows the rest to name-only while strictly staying within budget
    many_skills = [
        _skill(f"skill-{i:03d}", f"Detailed description for skill number {i} " * 8, scope="user")
        for i in range(60)
    ]
    usage_scores = {"skill-055": 15.0, "skill-042": 9.0}
    rendered = format_skills_for_prompt(
        many_skills,
        max_budget_tokens=450,
        usage_scores=usage_scores,
    )
    assert count_tokens(rendered) <= 450
    assert "skill-055" in rendered
    assert "skill-042" in rendered
    assert "Additional (name-only):" in rendered
    # High-usage skills appear before unused skills and keep their descriptions
    pos_55 = rendered.index("skill-055")
    pos_00 = rendered.index("skill-000")
    assert pos_55 < pos_00


@pytest.mark.asyncio
async def test_skill_tool_records_usage_on_load(tmp_path: Path) -> None:
    skill_dir = tmp_path / "deploy"
    skill_dir.mkdir()
    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text("# Deploy Skill\nSteps here.", encoding="utf-8")

    usage_store = SkillUsageStore(tmp_path / "usage.json")
    skill_obj = Skill(
        name="deploy",
        description="Deploy to staging",
        dir=KaosPath.unsafe_from_local_path(skill_dir),
        skill_md_file=KaosPath.unsafe_from_local_path(skill_md),
        scope="project",
    )
    runtime = SimpleNamespace(
        skills={"deploy": skill_obj},
        skill_roots_loader=None,
        skill_usage_store=usage_store,
        llm=SimpleNamespace(max_context_size=128_000),
    )
    tool = SkillTool(runtime)  # type: ignore[arg-type]
    res = await tool(SkillParams(name="deploy"))
    assert not res.is_error
    assert usage_store.score("deploy") >= 0.99
