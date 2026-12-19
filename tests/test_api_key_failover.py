"""Tests for api-key failover when a provider's retries are exhausted.

The retry layer tries the *same endpoint* with another account before it falls
back to a different ``backup`` provider, because a second account keeps model,
context window and tool schemas identical.  Covers:

  - ``prompting._run_single_prompt`` rotating to key #1 on a retryable error
  - giving up and delegating to backup providers when every key failed
  - NOT rotating on a deterministic client error (400)
  - NOT rotating when the provider declares a single key
  - ``_record_step_usage`` feeding the ledger from a ``StatusUpdate``
  - the happy path leaving ``_cached_index`` untouched
"""

from __future__ import annotations

from typing import Any, Callable
from unittest.mock import AsyncMock

import pytest
from kosong.chat_provider import APIConnectionError, APIStatusError

import kimix.base as base
import kimix.utils.prompting as prompt_mod
from kimix.utils import api_keys as api_keys_mod
from kimix.utils import api_usage as api_usage_mod
from kimix.utils import config as config_mod


# ── Fakes ──────────────────────────────────────────────────────────────────


class _Status:
    context_usage = 0.0
    context_tokens = 0


class _LLM:
    def __init__(self, model_name: str = "primary-model") -> None:
        self.model_name = model_name
        self.chat_provider = AsyncMock()


class _Runtime:
    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.oauth = None
        self.config = None


class _Session:
    """Minimal session double: ``exc_fn(call_count) -> Exception | None``."""

    def __init__(
        self,
        provider: dict[str, Any],
        exc_fn: Callable[[int], Exception | None] | None = None,
    ) -> None:
        self.status = _Status()
        self._cancel_event = None
        self._closed = False
        self._exc_fn = exc_fn
        self.call_count = 0
        self._runtime = _Runtime(_LLM())
        soul = type("Soul", (), {"runtime": self._runtime})()
        self._cli = type("Cli", (), {"soul": soul, "session": type("S", (), {"id": "sid"})()})()
        self._custom_data = {"_active_provider_dict": provider}
        self._custom_config = {"provider_dict": provider}

    def get_custom_data(self) -> dict[str, Any]:
        return self._custom_data

    def get_custom_config(self) -> dict[str, Any]:
        return self._custom_config

    async def prompt(self, prompt_str: str, *, merge_wire_messages: bool = False):
        self.call_count += 1
        if self._exc_fn is not None:
            exc = self._exc_fn(self.call_count)
            if exc is not None:
                raise exc
        if False:  # pragma: no cover - keeps this an async generator
            yield None

    def cancel(self) -> None:
        pass


def _provider(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": "test-model",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": ["sk-account-a", "sk-account-b"],
        "_cached_index": 0,
    }
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def quiet(monkeypatch: pytest.MonkeyPatch):
    """Silence streaming output and the inter-attempt sleep."""
    monkeypatch.setattr(prompt_mod.base._stream, "colorful_print_word", lambda *a, **k: None)
    monkeypatch.setattr(prompt_mod.base._stream, "print_word", lambda *a, **k: None)
    monkeypatch.setattr(prompt_mod, "print_agent_json", AsyncMock())
    monkeypatch.setattr(prompt_mod, "print_agent_json_flush_text", lambda *a, **k: None)
    monkeypatch.setattr(prompt_mod, "_print_usage", lambda *a, **k: None)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(prompt_mod.asyncio, "sleep", _no_sleep)
    old_provider = base._default_provider
    old_sub = base._default_sub_providers
    base.set_default_sub_providers([])
    yield
    base._default_provider = old_provider
    base._default_sub_providers = old_sub


@pytest.fixture
def switch_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture every provider switch the retry layer performs."""
    calls: list[dict[str, Any]] = []

    async def _fake_switch(session: Any, provider_dict: dict[str, Any]) -> bool:
        calls.append(dict(provider_dict))
        # Mirror the real switch: the session's live provider becomes this dict.
        session._custom_data["_active_provider_dict"] = provider_dict
        return True

    monkeypatch.setattr(prompt_mod, "_switch_session_provider", _fake_switch)
    return calls


def _run(session: _Session) -> bool:
    import asyncio

    return asyncio.run(
        prompt_mod._run_single_prompt(
            session=session,
            prompt_str="hello",
            output_function=None,
            cancel_callable=None,
            merge_wire_messages=False,
            info_print=False,
        )
    )


# ── Rotation on retry exhaustion ───────────────────────────────────────────


def test_rotates_to_the_next_key_when_retries_are_exhausted(switch_calls):
    provider = _provider()
    # Three failures exhaust _run_prompt_attempts' budget on account #0, then
    # the switch to account #1 succeeds.
    session = _Session(provider, exc_fn=lambda n: APIConnectionError("reset") if n <= 3 else None)

    assert _run(session) is True
    assert session.call_count == 4
    # Exactly one switch, and it kept the same URL/model -- only the key moved.
    assert len(switch_calls) == 1
    switched = switch_calls[0]
    assert switched["url"] == provider["url"]
    assert switched["model"] == provider["model"]
    assert api_keys_mod.resolve_index(switched) == 1
    assert api_keys_mod.active_api_key(switched) == "sk-account-b"


def test_rotated_index_is_persisted_to_the_config_file(tmp_path, switch_calls):
    path = tmp_path / "provider.json"
    import orjson

    path.write_bytes(orjson.dumps({**_provider(), "_cached_index": 0}))
    provider = config_mod._read_json_file(path)
    config_mod._mark_root_provider_source(provider, path)
    base.set_default_provider(provider)

    session = _Session(provider, exc_fn=lambda n: APIConnectionError("reset") if n <= 3 else None)
    assert _run(session) is True
    # The file now remembers the account that worked.
    assert orjson.loads(path.read_bytes())["_cached_index"] == 1
    assert provider["_cached_index"] == 1


def test_does_not_rotate_on_a_deterministic_client_error(switch_calls):
    provider = _provider()
    session = _Session(provider, exc_fn=lambda n: APIStatusError(400, "invalid request"))

    with pytest.raises(APIStatusError):
        _run(session)
    # A bad request fails identically on every account: no rotation at all.
    assert switch_calls == []
    assert provider["_cached_index"] == 0


def test_does_not_rotate_with_a_single_key(switch_calls):
    provider = _provider(api_key="sk-only")
    session = _Session(provider, exc_fn=lambda n: APIConnectionError("reset"))

    with pytest.raises(APIConnectionError):
        _run(session)
    assert switch_calls == []


def test_walks_every_account_before_backup_providers(monkeypatch, switch_calls):
    """#0 -> #1 -> #2, then the backup provider; every key is tried exactly once."""
    provider = _provider(api_key=["sk-a", "sk-b", "sk-c"])
    base.set_default_sub_providers([{"role": "backup", **_provider(model="backup-model")}])
    session = _Session(provider, exc_fn=lambda n: APIConnectionError("reset"))

    with pytest.raises(APIConnectionError):
        _run(session)

    # Two rotations on the same URL, then the backup provider (a different model).
    key_switches = [c for c in switch_calls if c.get("model") == "test-model"]
    assert [api_keys_mod.resolve_index(c) for c in key_switches] == [1, 2]
    assert any(c.get("model") == "backup-model" for c in switch_calls)
    # Each of the 3 accounts burns the full 3-attempt budget, then the backup
    # provider burns its own 3: the retry budget is per provider, not global.
    assert session.call_count == 3 * 3 + 3


def test_rotation_stops_when_a_later_account_succeeds(switch_calls):
    """Account #0 is dead but #1 works: the third account is never touched."""
    provider = _provider(api_key=["sk-a", "sk-b", "sk-c"])
    # The whole retry budget on account #0 fails; from attempt 4 on it succeeds
    # (which is account #1, since 3 attempts = one exhausted provider).
    session = _Session(
        provider,
        exc_fn=lambda n: APIConnectionError("reset") if n <= 3 else None,
    )

    assert _run(session) is True
    assert session.call_count == 4
    assert [api_keys_mod.resolve_index(c) for c in switch_calls] == [1]
    assert api_keys_mod.active_api_key(switch_calls[0]) == "sk-b"


def test_a_single_failure_within_budget_does_not_rotate(switch_calls):
    """One transient error is retried on the SAME account -- no key churn."""
    provider = _provider(api_key=["sk-a", "sk-b"])
    session = _Session(
        provider,
        exc_fn=lambda n: APIConnectionError("reset") if n == 1 else None,
    )

    assert _run(session) is True
    assert switch_calls == []
    assert provider["_cached_index"] == 0


def test_success_leaves_the_index_alone(switch_calls):
    provider = _provider(**{"_cached_index": 1})
    session = _Session(provider)

    assert _run(session) is True
    assert switch_calls == []
    assert provider["_cached_index"] == 1


def test_tried_keys_are_reset_between_prompts(switch_calls):
    provider = _provider()
    session = _Session(provider, exc_fn=lambda n: APIConnectionError("reset") if n <= 3 else None)
    assert _run(session) is True
    assert session._kimix_tried_api_keys == {0, 1}

    # A new turn starts with a clean budget: account #0 may be healthy again.
    session._exc_fn = lambda n: None
    assert _run(session) is True
    assert session._kimix_tried_api_keys == set()


# ── Usage accounting hook ──────────────────────────────────────────────────


class _StatusUpdate:
    def __init__(self, usage: Any, stream_seconds: float | None = None, tps: float | None = None):
        self.token_usage = usage
        self.stream_seconds = stream_seconds
        self.tokens_per_second = tps


class _Usage:
    def __init__(self, input_other: int = 0, output: int = 0, cache_read: int = 0):
        self.input_other = input_other
        self.output = output
        self.input_cache_read = cache_read
        self.input_cache_creation = 0


def test_record_step_usage_feeds_the_active_account(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    provider = _provider(**{"_cached_index": 1})
    session = _Session(provider)

    prompt_mod._record_step_usage(
        session, _StatusUpdate(_Usage(input_other=200, output=40, cache_read=9), 2.0, 20.0)
    )

    ledger = orjson_loads(api_usage_mod.ledger_path(tmp_path))
    assert len(ledger) == 1
    record = next(iter(ledger.values()))
    assert record["index"] == 1
    assert record["input_tokens"] == 200
    assert record["output_tokens"] == 40
    assert record["cache_read_tokens"] == 9
    assert record["steps"] == 1
    assert record["last_tokens_per_second"] == 20.0


def orjson_loads(path):
    import orjson

    return orjson.loads(path.read_bytes())


def test_record_step_usage_ignores_non_status_messages(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = _Session(_provider())
    prompt_mod._record_step_usage(session, object())
    assert not api_usage_mod.ledger_path(tmp_path).exists()


def test_record_step_usage_survives_a_broken_ledger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ledger = api_usage_mod.ledger_path(tmp_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text("not json", encoding="utf-8")
    session = _Session(_provider())
    # Must not raise: a bad ledger never breaks a turn.
    prompt_mod._record_step_usage(session, _StatusUpdate(_Usage(input_other=5)))
    assert orjson_loads(ledger)


def test_rotation_helpers_classify_errors():
    assert prompt_mod._switches_api_key(APIStatusError(429, "slow down")) is True
    assert prompt_mod._switches_api_key(APIConnectionError("reset")) is True
    assert prompt_mod._switches_api_key(APIStatusError(400, "bad")) is False
    assert prompt_mod._switches_api_key(None) is False