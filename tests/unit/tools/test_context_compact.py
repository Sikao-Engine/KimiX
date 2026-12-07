"""Tests for the ``compact`` tool (kimi_cli.tools.context).

Regression target: compaction is now hard-gated on context usage. When usage
is below the 15% floor the tool must refuse (ToolError) and never touch the
context; at/above the floor it proceeds to compact normally.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from kimi_agent_sdk import ToolError, ToolOk
from kimi_cli.soul.kimisoul import KimiSoul

from kimi_cli.tools.context import MIN_CONTEXT_USAGE, CompactParams, compact


def _mock_soul(context_usage: float) -> MagicMock:
    soul = MagicMock(spec=KimiSoul)
    status = MagicMock()
    status.context_usage = context_usage
    status.step_count = 100  # far past any cooldown
    soul.status = status
    # ``custom_data`` is not part of the KimiSoul spec; give a real dict so the
    # cooldown bookkeeping path is exercised deterministically.
    soul.custom_data = {}
    soul.compact_context = AsyncMock()
    return soul


@pytest.fixture()
def tool() -> compact:
    return compact()


def test_floor_is_fifteen_percent() -> None:
    """The hard floor is 15% (lowered from 30%)."""
    assert MIN_CONTEXT_USAGE == pytest.approx(0.15)


def test_tool_description_advertises_fifteen_percent() -> None:
    """The agent-facing description states the 15% floor."""
    assert "Rejected below 15%." in compact.description
    assert "30%" not in compact.description


async def test_reject_below_floor(
    tool: compact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Usage under 15% -> ToolError and no compaction performed."""
    soul = _mock_soul(context_usage=0.10)
    monkeypatch.setattr(
        "kimi_cli.tools.context.get_current_soul_or_none", lambda: soul
    )

    result = await tool(CompactParams(mode="retentive"))

    assert isinstance(result, ToolError)
    assert "not high enough" in result.message
    assert "10%" in result.message
    assert "15%" in result.message
    soul.compact_context.assert_not_awaited()


async def test_usage_between_15_and_30_percent_now_compacts(
    tool: compact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """20% usage used to be rejected at the old 30% floor; it is allowed now."""
    soul = _mock_soul(context_usage=0.20)
    monkeypatch.setattr(
        "kimi_cli.tools.context.get_current_soul_or_none", lambda: soul
    )

    result = await tool(CompactParams(mode="retentive"))

    assert isinstance(result, ToolOk)
    soul.compact_context.assert_awaited_once()


async def test_boundary_at_floor_allows_compaction(
    tool: compact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Usage exactly at the floor (15%) is allowed and compacts."""
    soul = _mock_soul(context_usage=MIN_CONTEXT_USAGE)
    monkeypatch.setattr(
        "kimi_cli.tools.context.get_current_soul_or_none", lambda: soul
    )

    result = await tool(CompactParams(mode="retentive"))

    assert isinstance(result, ToolOk)
    soul.compact_context.assert_awaited_once()


async def test_just_below_floor_rejected(
    tool: compact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """14% usage sits just under the floor and is refused."""
    soul = _mock_soul(context_usage=0.14)
    monkeypatch.setattr(
        "kimi_cli.tools.context.get_current_soul_or_none", lambda: soul
    )

    result = await tool(CompactParams(mode="retentive"))

    assert isinstance(result, ToolError)
    assert "14%" in result.message
    soul.compact_context.assert_not_awaited()


async def test_high_usage_compacts(
    tool: compact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normal high-usage flow returns ToolOk and updates cooldown state."""
    soul = _mock_soul(context_usage=0.80)
    monkeypatch.setattr(
        "kimi_cli.tools.context.get_current_soul_or_none", lambda: soul
    )

    result = await tool(CompactParams(mode="balanced"))

    assert isinstance(result, ToolOk)
    soul.compact_context.assert_awaited_once()
    assert soul.custom_data["last_compact_step"] == 100


async def test_zero_usage_rejected(
    tool: compact, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh/empty session (0% usage) is rejected by the floor guard."""
    soul = _mock_soul(context_usage=0.0)
    monkeypatch.setattr(
        "kimi_cli.tools.context.get_current_soul_or_none", lambda: soul
    )

    result = await tool(CompactParams(mode="retentive"))

    assert isinstance(result, ToolError)
    soul.compact_context.assert_not_awaited()
