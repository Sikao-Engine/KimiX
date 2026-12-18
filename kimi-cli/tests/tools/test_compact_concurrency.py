"""Serialization test for the compact tool."""

from __future__ import annotations

import asyncio

import pytest

import kimi_cli.tools.context as context_mod


class _Status:
    context_usage = 0.5
    step_count = 10


class _FakeSoul:
    def __init__(self) -> None:
        self.status = _Status()
        self.custom_data: dict[str, object] = {}
        self.calls = 0
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def compact_context(self, **kwargs) -> None:
        self.calls += 1
        self.entered.set()
        await self.release.wait()


async def test_concurrent_compact_calls_serialize(monkeypatch: pytest.MonkeyPatch) -> None:
    soul = _FakeSoul()
    monkeypatch.setattr(context_mod, "KimiSoul", _FakeSoul)
    monkeypatch.setattr(context_mod, "get_current_soul_or_none", lambda: soul)
    tool = context_mod.compact()

    first = asyncio.create_task(
        tool(context_mod.CompactParams(mode="retentive"))
    )
    await asyncio.wait_for(soul.entered.wait(), timeout=5)
    second = asyncio.create_task(
        tool(context_mod.CompactParams(mode="retentive"))
    )
    await asyncio.sleep(0.05)
    assert soul.calls == 1
    soul.release.set()
    r1, r2 = await asyncio.wait_for(asyncio.gather(first, second), timeout=10)
    assert not r1.is_error, r1.message
    assert r2.is_error
    assert "too soon" in r2.message
    assert soul.calls == 1
    assert soul.custom_data["last_compact_step"] == 10
