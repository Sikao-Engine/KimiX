"""Offline deterministic efficiency benchmarks for MiniMax Code Efficiency Plan.

Verifies quantitative efficiency targets without network or live LLM calls:
  1. Tool Search deferral: >= 40% schema token reduction & catalog <= 2,000 tokens.
  2. Prefix Freeze: 100% prefix hash stability across mid-window mutations.
  3. Skill Catalog budget: <= min(2% window, 1,200) tokens + 120-char desc cap.
  4. Async Compaction + Constraint Ledger: 100% tail preservation, bounded summary,
   active constraints <= 500 tokens (plain TextPart).
5. Browser Compact DOM: >= 75% token reduction vs legacy JSON snapshot.
6. Computer Use Semantic Diff: >= 60% token reduction vs full UIA capture.
"""

from __future__ import annotations

import asyncio
from typing import Any

import orjson
import pytest
from kaos.path import KaosPath
from kosong.chat_provider import TokenUsage
from kosong.message import Message
from kosong.tooling import CallableTool2, Tool, ToolOk, ToolReturnValue
from pydantic import BaseModel, Field

from kimi_cli.skill import Skill, compute_skill_catalog_budget, format_skills_for_prompt
from kimi_cli.soul.async_compaction import AsyncCompactionManager
from kimi_cli.soul.compaction import CompactionResult, compute_summary_token_cap
from kimi_cli.soul.constraint_ledger import ConstraintLedger
from kimi_cli.soul.prefix_freeze import PrefixFreezeWindow
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.browser_use.backend import render_compact_snapshot
from kimi_cli.tools.computer_use.diff import (
    ElementSnapshot,
    compute_semantic_diff,
    render_compact_elements,
)
from kimi_cli.utils.tokens import count_tokens, count_tool_tokens
from kimi_cli.wire.types import TextPart


class _RichParams(BaseModel):
    repository: str = Field(description="Owner and repository name in 'owner/repo' format.")
    branch: str = Field(default="main", description="Target branch name for the operation.")
    filter_expr: str = Field(default="", description="Optional query filter expression.")
    limit: int = Field(default=50, description="Maximum number of records to return.")
    include_archived: bool = Field(default=False, description="Include archived items.")


class _BenchTool(CallableTool2[_RichParams]):
    params: type[_RichParams] = _RichParams

    def __init__(self, name: str, description: str) -> None:
        super().__init__(name=name, description=description)

    async def __call__(self, params: _RichParams) -> ToolReturnValue:
        return ToolOk(output="ok", brief="ok")


def test_benchmark_1_tool_search_schema_token_reduction() -> None:
    toolset = KimiToolset()
    for i in range(6):
        toolset.add(
            _BenchTool(f"builtin_{i}", f"Core builtin engineering tool #{i}."),
            source="builtin",
        )
    for srv_idx in range(4):
        for tool_idx in range(20):
            toolset.add(
                _BenchTool(
                    f"mcp__server{srv_idx}__op_{tool_idx:02d}",
                    f"Execute remote operation {tool_idx} on server {srv_idx} with structured filters and pagination.",
                ),
                source="mcp",
                server_name=f"server{srv_idx}",
            )

    baseline_tokens = count_tool_tokens(toolset.sorted_tools)
    assert toolset.apply_extension_deferral(max_context_size=128_000) is True

    deferred_schema_tokens = count_tool_tokens(toolset.sorted_tools)
    catalog = toolset.render_deferred_catalog(max_tokens=2_000)
    catalog_tokens = count_tokens(catalog)

    assert catalog_tokens <= 2_000
    total_after = deferred_schema_tokens + catalog_tokens
    reduction_ratio = 1.0 - (total_after / baseline_tokens)
    assert reduction_ratio >= 0.40, (
        f"Expected >= 40% reduction, got {reduction_ratio:.1%} "
        f"(baseline={baseline_tokens}, after={total_after})"
    )


def test_benchmark_2_prefix_freeze_100pct_stability() -> None:
    window = PrefixFreezeWindow(enabled=True)
    tools = [
        Tool(name=f"tool_{i}", description=f"Tool {i}", parameters={"type": "object", "properties": {}})
        for i in range(12)
    ]
    base_prompt = "Stable system prompt instructions for engineering tasks."

    _, _ = window.get_frozen(base_prompt, tools)
    expected_hash = window.prefix_hash
    assert expected_hash is not None

    hashes: list[str | None] = []
    for step in range(10):
        window.record_tool_mutation("tool_added", f"dynamic_tool_{step}")
        if step % 3 == 0:
            window.record_skill_change(f"updated skill_{step}")
        p, t = window.get_frozen(
            f"{base_prompt}\nDynamic drift {step}",
            [*tools, Tool(name=f"dynamic_tool_{step}", description="new", parameters={})],
        )
        assert p == base_prompt
        assert len(t) == len(tools)
        hashes.append(window.prefix_hash)

    assert all(h == expected_hash for h in hashes)


def test_benchmark_3_skill_catalog_budget_enforcement() -> None:
    skills = [
        Skill(
            name=f"enterprise-skill-{i:03d}",
            description=f"Comprehensive enterprise workflow guide #{i}: " + ("details " * 250),
            dir=KaosPath(f"/skills/s{i}"),
            skill_md_file=KaosPath(f"/skills/s{i}/SKILL.md"),
            scope="user" if i % 2 == 0 else "project",
        )
        for i in range(100)
    ]
    window_size = 128_000
    budget = compute_skill_catalog_budget(window_size)
    assert budget == min(int(0.02 * window_size), 1_200)
    rendered = format_skills_for_prompt(
        skills,
        max_context_size=window_size,
        usage_scores={"enterprise-skill-099": 25.0},
    )
    assert count_tokens(rendered) <= budget
    assert "enterprise-skill-099" in rendered
    for line in rendered.splitlines():
        if line.strip().startswith("- Description:"):
            assert len(line.strip()) <= 140


@pytest.mark.asyncio
async def test_benchmark_4_async_compaction_tail_and_constraints() -> None:
    gate = asyncio.Event()

    class _MockComp:
        async def compact(self, messages: list[Message], llm: Any, **kwargs: Any) -> CompactionResult:
            await gate.wait()
            return CompactionResult(
                messages=[Message(role="user", content=[TextPart(text="Summary")]), messages[-1]],
                usage=TokenUsage(input_other=60_000, output=150),
                compaction_id="bench_cid",
                shadowed_tokens=55_000,
            )

    class _MockLLM:
        max_context_size = 128_000
        chat_provider = object()

    mgr = AsyncCompactionManager(_MockComp(), soft_trigger_ratio=0.6)
    history = [Message(role="user" if i % 2 == 0 else "assistant", content=[TextPart(text=f"m{i}")]) for i in range(6)]
    assert mgr.maybe_start(history=history, token_count=80_000, llm=_MockLLM()) is True

    # Append 4 new turns concurrently while compaction is running
    concurrent_tail = [
        Message(role="user" if i % 2 == 0 else "assistant", content=[TextPart(text=f"concurrent_{i}")])
        for i in range(4)
    ]
    history.extend(concurrent_tail)
    gate.set()
    assert await mgr.await_ready(timeout=2.0) is not None

    swapped = mgr.consume_if_compatible(history)
    assert swapped is not None
    merged, _ = swapped
    merged_texts = [m.extract_text(" ") for m in merged]
    for i in range(4):
        assert f"concurrent_{i}" in merged_texts

    # Summary cap and constraint ledger budget invariants
    assert compute_summary_token_cap(128_000) <= 25_000
    assert compute_summary_token_cap(500_000) == 25_000

    ledger = ConstraintLedger(None)
    for i in range(30):
        ledger.add(f"Always enforce engineering constraint #{i} across all modules", kind="constraint")
    rendered = ledger.render_for_prompt(max_tokens=500)
    assert count_tokens(rendered) <= 500
    assert "<system-reminder>" not in rendered


def test_benchmark_5_browser_compact_dom_reduction() -> None:
    elements: list[dict[str, Any]] = []
    for i in range(1, 51):
        elements.append(
            {
                "index": i,
                "tag": "a" if i % 3 == 0 else ("input" if i % 3 == 1 else "button"),
                "role": "link" if i % 3 == 0 else ("textbox" if i % 3 == 1 else "button"),
                "name": f"Action Item {i}",
                "text": f"Action Item {i}",
                "placeholder": f"Enter value for field {i}" if i % 3 == 1 else "",
                "value": f"val_{i}" if i % 3 == 1 else "",
                "href": f"https://example.com/items/{i}" if i % 3 == 0 else "",
                "checked": None,
                "disabled": False,
                "expanded": None,
                "selected": None,
                "required": i % 3 == 1,
                "readonly": False,
                "id": f"control-id-{i}",
                "data_testid": f"testid-control-{i}",
                "selector": f"#control-id-{i}",
                "bounds": {"x": 120, "y": 40 * i, "width": 240, "height": 36},
                "children": [{"tag": "span", "text": f"Action Item {i}"}],
            }
        )

    legacy_json = orjson.dumps(
        {
            "url": "https://example.com/dashboard",
            "title": "Dashboard",
            "snapshot_id": "snap_123",
            "element_total": len(elements),
            "truncated": False,
            "elements": elements,
        },
        option=orjson.OPT_INDENT_2,
    ).decode("utf-8")
    compact_text = render_compact_snapshot(
        elements=elements,
        url="https://example.com/dashboard",
        title="Dashboard",
        tab=1,
        tab_count=1,
        element_total=len(elements),
        snapshot_id="snap_123",
    )

    legacy_tokens = count_tokens(legacy_json)
    compact_tokens = count_tokens(compact_text)
    reduction = 1.0 - (compact_tokens / legacy_tokens)
    assert reduction >= 0.75, (
        f"Expected >= 75% compact DOM token reduction, got {reduction:.1%} "
        f"(legacy={legacy_tokens}, compact={compact_tokens})"
    )


def test_benchmark_6_computer_use_semantic_diff_reduction() -> None:
    before = [
        ElementSnapshot(
            index=i,
            role="Button" if i % 2 == 0 else "Edit",
            label=f"Control {i} with descriptive accessibility label",
            bounds=(10, 24 * i, 260, 24 * i + 20),
            value=None if i % 2 == 0 else f"field_value_{i}",
            enabled=True,
        )
        for i in range(1, 81)
    ]
    # Simulate typing into control #3 (only 1 element changes value)
    after = [
        (
            ElementSnapshot(
                index=e.index,
                role=e.role,
                label=e.label,
                bounds=e.bounds,
                value="updated_input_value",
                enabled=e.enabled,
            )
            if e.index == 3
            else e
        )
        for e in before
    ]

    full_capture_text = render_compact_elements(after)
    diff = compute_semantic_diff(before, after)
    diff_text = diff.text

    full_tokens = count_tokens(full_capture_text)
    diff_tokens = count_tokens(diff_text)
    reduction = 1.0 - (diff_tokens / full_tokens)
    assert reduction >= 0.60, (
        f"Expected >= 60% semantic diff token reduction, got {reduction:.1%} "
        f"(full={full_tokens}, diff={diff_tokens})"
    )
    assert diff.unchanged_count == 79
