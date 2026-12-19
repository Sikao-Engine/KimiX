"""Tests for api-key rotation and usage accounting in the HTTP server path.

``kimix.server.session_manager`` bypasses ``kimix.utils.prompting``, so it needs
its own hook into both features.  Covers:

  - ``_record_active_key_usage`` feeding the ledger from a ``StatusUpdate``
  - ``SessionManager.prompt`` rotating to the next account before touching a
    ``backup`` provider, and persisting ``_cached_index``
  - the error line, i.e. that a failing rotation never masquerades as success
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import orjson
import pytest
from kosong.chat_provider import APIStatusError

import kimix.base as base
from kimix.utils import api_keys as api_keys_mod
from kimix.utils import api_usage as api_usage_mod
from kimix.utils import prompting as prompt_mod


# ── Fakes ──────────────────────────────────────────────────────────────────


class _Status:
    context_usage = 0.0
    context_tokens = 0


class _LLM:
    def __init__(self, model_name: str = "primary") -> None:
        self.model_name = model_name
        self.chat_provider = AsyncMock()


class _Runtime:
    def __init__(self) -> None:
        self.llm = _LLM()
        self.oauth = None
        self.config = None


class _Session:
    """SDK-session double used by ``SessionManager.prompt``."""

    def __init__(self, provider: dict[str, Any], outcomes: list[Any]) -> None:
        self.status = _Status()
        self._cancel_event = None
        self._closed = False
        self._outcomes = list(outcomes)
        self.calls = 0
        self._runtime = _Runtime()
        soul = type("Soul", (), {"runtime": self._runtime})()
        self._cli = type(
            "Cli", (), {"soul": soul, "session": type("S", (), {"id": "sid"})()}
        )()
        self._custom_data = {"_active_provider_dict": provider}
        self._custom_config = {"provider_dict": provider}

    def get_custom_data(self) -> dict[str, Any]:
        return self._custom_data

    def get_custom_config(self) -> dict[str, Any]:
        return self._custom_config

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False):
        self.calls += 1
        outcome = self._outcomes.pop(0) if self._outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        if outcome is not None:
            yield outcome

    def cancel(self) -> None:
        pass


def _provider(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": "primary",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": ["sk-account-a", "sk-account-b"],
        "_cached_index": 0,
    }
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def clean_globals():
    old_provider = base._default_provider
    old_sub = base._default_sub_providers
    base.set_default_sub_providers([])
    yield
    base._default_provider = old_provider
    base._default_sub_providers = old_sub


# ── _record_active_key_usage ───────────────────────────────────────────────


class _StatusUpdate:
    def __init__(self, usage: Any) -> None:
        self.token_usage = usage
        self.stream_seconds = 1.0
        self.tokens_per_second = 10.0


class _Usage:
    def __init__(self, input_other: int = 0, output: int = 0) -> None:
        self.input_other = input_other
        self.output = output
        self.input_cache_read = 0
        self.input_cache_creation = 0


def test_record_active_key_usage_writes_the_ledger(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provider = _provider(**{"_cached_index": 1})
    base.set_default_provider(provider)

    from kimix.server.session_manager import _record_active_key_usage

    _record_active_key_usage(_StatusUpdate(_Usage(input_other=500, output=60)))

    ledger = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    assert len(ledger) == 1
    record = next(iter(ledger.values()))
    assert record["index"] == 1
    assert record["input_tokens"] == 500
    assert record["output_tokens"] == 60


def test_record_active_key_usage_ignores_other_messages(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base.set_default_provider(_provider())
    from kimix.server.session_manager import _record_active_key_usage

    _record_active_key_usage(object())
    assert not api_usage_mod.ledger_path(tmp_path).exists()


def test_record_active_key_usage_without_a_provider(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    base.set_default_provider(None)
    from kimix.server.session_manager import _record_active_key_usage

    # Must not raise.
    _record_active_key_usage(_StatusUpdate(_Usage(input_other=1)))


# ── SessionManager.prompt rotation ─────────────────────────────────────────


def _fake_rebuild(switches: list[dict[str, Any]]) -> Any:
    """Stand-in for ``api_keys._rebuild_session_on_provider``."""

    async def _rebuild(session: Any, provider_dict: dict[str, Any]) -> bool:
        switches.append(dict(provider_dict))
        session._custom_data["_active_provider_dict"] = provider_dict
        return True

    return _rebuild


def _patch_server(monkeypatch: pytest.MonkeyPatch, sdk_session: _Session) -> list[dict[str, Any]]:
    """Route SessionManager's session creation to *sdk_session*."""
    switches: list[dict[str, Any]] = []

    async def _fake_switch(session: Any, provider_dict: dict[str, Any]) -> bool:
        switches.append(dict(provider_dict))
        session._custom_data["_active_provider_dict"] = provider_dict
        return True

    monkeypatch.setattr(prompt_mod, "_switch_session_provider", _fake_switch)
    # ``api_keys._rebuild_session_on_provider`` imports the symbol at call time
    # from ``prompting``; patch that module attribute explicitly so the rotation
    # goes through this fake instead of the real provider rebuild.
    monkeypatch.setattr("kimix.utils.api_keys._rebuild_session_on_provider", _fake_rebuild(switches))
    monkeypatch.setattr(
        "kimix.server.session_manager._create_session_async",
        AsyncMock(return_value=sdk_session),
    )
    return switches


async def _prompt_once(provider: dict[str, Any], outcomes: list[Any], monkeypatch, tmp_path) -> Any:
    from kimix.server.session_manager import SessionManager

    monkeypatch.chdir(tmp_path)
    base.set_default_provider(provider)
    sdk_session = _Session(provider, outcomes)
    switches = _patch_server(monkeypatch, sdk_session)
    manager = SessionManager()
    info = await manager.create_session(title="api key rotation")
    result = await manager.prompt(info.id, "hello")
    return result, sdk_session, switches


@pytest.mark.asyncio
async def test_server_prompt_rotates_to_the_next_key(monkeypatch, tmp_path):
    """Retries exhausted on #0 -> switch to #1 on the SAME url, then succeed."""
    from kimi_cli.wire.types import TextPart

    provider = _provider(api_key=["sk-account-a", "sk-account-b"], **{"_cached_index": 0})
    result, session, switches = await _prompt_once(
        provider,
        [APIStatusError(429, "rate limited"), TextPart(text="recovered on key 1")],
        monkeypatch,
        tmp_path,
    )

    assert session.calls == 2
    assert len(switches) == 1
    # Same endpoint and model: only the account moved.
    assert switches[0]["url"] == provider["url"]
    assert switches[0]["model"] == provider["model"]
    assert api_keys_mod.resolve_index(switches[0]) == 1
    assert provider["_cached_index"] == 1
    text = [p["text"] for p in result["parts"] if p.get("type") == "text"]
    assert any("recovered on key 1" in t for t in text)
    assert any("Retries exhausted; switching to API key #1" in t for t in text)


@pytest.mark.asyncio
async def test_server_prompt_stops_when_every_key_failed(monkeypatch, tmp_path):
    """All accounts exhausted -> the error surfaces (no silent success)."""
    provider = _provider(api_key=["sk-a", "sk-b"], **{"_cached_index": 0})
    result, session, switches = await _prompt_once(
        provider,
        [
            APIStatusError(500, "boom-0"),
            APIStatusError(500, "boom-1"),
        ],
        monkeypatch,
        tmp_path,
    )

    # One rotation (#0 -> #1); a second would wrap back to an already-tried key.
    # The failing account plus the rotated one were each attempted exactly once
    # by the fake (which raises once per recorded outcome).
    assert len(switches) == 1
    assert session.calls == 2
    assert provider["_cached_index"] == 1
    finish = [p for p in result["parts"] if p.get("type") == "step-finish"]
    assert finish and "boom-1" in str(finish[0].get("reason", ""))


@pytest.mark.asyncio
async def test_server_prompt_does_not_rotate_on_a_client_error(monkeypatch, tmp_path):
    """A deterministic 400 fails identically on every account."""
    provider = _provider()
    _result, session, switches = await _prompt_once(
        provider,
        [APIStatusError(400, "invalid request")],
        monkeypatch,
        tmp_path,
    )
    assert switches == []
    assert provider["_cached_index"] == 0


@pytest.mark.asyncio
async def test_server_prompt_without_a_key_array_does_not_rotate(monkeypatch, tmp_path):
    provider = _provider(api_key="sk-single")
    _result, _session, switches = await _prompt_once(
        provider,
        [APIStatusError(429, "rate limited")],
        monkeypatch,
        tmp_path,
    )
    assert switches == []


@pytest.mark.asyncio
async def test_server_prompt_persists_the_rotated_index(monkeypatch, tmp_path):
    config_path = tmp_path / "provider.json"
    config_path.write_bytes(orjson.dumps(_provider(api_key=["sk-a", "sk-b"])))
    from kimix.utils import config as config_mod

    provider = config_mod._read_json_file(config_path)
    config_mod._mark_root_provider_source(provider, config_path)

    await _prompt_once(
        provider,
        [APIStatusError(429, "rate limited"), None],
        monkeypatch,
        tmp_path,
    )
    written = orjson.loads(config_path.read_bytes())
    assert written["_cached_index"] == 1
    assert written["api_key"] == ["sk-a", "sk-b"]