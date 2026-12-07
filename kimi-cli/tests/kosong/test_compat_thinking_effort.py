"""Regression tests for the unset reasoning-effort sentinel in compat providers.

``OpenAILegacy._reasoning_effort`` used to default to ``openai.omit``; it now
defaults to the private ``_UNSET_REASONING_EFFORT`` sentinel so the ``openai``
import can stay lazy.  The DeepSeek / ZAI ``thinking_effort`` properties kept
comparing against ``omit`` directly, so on a freshly constructed provider the
sentinel slipped into the ``reasoning_effort_to_thinking_effort`` branch —
returning ``None`` only by accident (the mapper has no default case).  These
tests pin the sentinel-safe behavior: the unset marker must never reach the
mapper.
"""

from __future__ import annotations

import pytest

from kosong.chat_provider import compat
from kosong.chat_provider.compat import DeepSeek, ZAI
from kosong.contrib.chat_provider.openai_legacy import _is_unset_effort


@pytest.mark.parametrize(
    "provider_cls,model",
    [(DeepSeek, "deepseek-chat"), (ZAI, "glm-4.6")],
)
def test_fresh_provider_never_maps_unset_effort(provider_cls, model, monkeypatch):
    """A provider that never saw ``with_thinking`` reports effort ``None``
    without feeding the unset sentinel to the effort mapper."""
    provider = provider_cls(model=model, api_key="test-key")
    assert _is_unset_effort(provider._reasoning_effort)

    def _boom(effort):
        raise AssertionError(f"effort mapper called with unset marker: {effort!r}")

    monkeypatch.setattr(compat, "reasoning_effort_to_thinking_effort", _boom)
    assert provider.thinking_effort is None


def test_deepseek_with_thinking_roundtrip():
    provider = DeepSeek(model="deepseek-chat", api_key="test-key")
    assert provider.with_thinking("high").thinking_effort == "high"
    assert provider.with_thinking("off").thinking_effort == "off"
    # The original instance is untouched (with_thinking copies).
    assert provider.thinking_effort is None
