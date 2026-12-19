"""Regression tests for the defects found in code review.

Each test here fails against the pre-review implementation, so the fixes cannot
silently regress:

  1. ``/api:<n>`` must actually switch with a live session (the caller used to
     pre-set ``_cached_index``, which made ``activate_api_key`` see "already
     active" and no-op -> the command was dead).
  2. The usage probe must never follow a redirect (that leaked every api key to
     the redirect target: httpx strips ``Authorization`` cross-origin but nothing
     at all for ``x-api-key``).
  3. ``_cached_index`` must be persisted into the file the ``api_key`` array
     actually lives in -- not the root file that merely linked to it.
  4. Bookkeeping keys left in a linked JSON must not be re-adopted as if they
     described the linked file.
  5. A throttling-marker substring in a *deterministic* client error (400/404/
     422) must not trigger a rotation.
  6. The server's tried-key set must not outlive one turn.
  7. Server usage accounting must charge the session's live provider.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import orjson
import pytest
from kosong.chat_provider import APIStatusError

import kimix.base as base
import kimix.utils._globals as _globals
from kimix.cli_impl import commands
from kimix.utils import api_keys as api_keys_mod
from kimix.utils import api_usage as api_usage_mod
from kimix.utils import config as config_mod
from kimix.utils import prompting as prompt_mod


def _provider(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": "test-model",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": ["sk-aaaaaa111111", "sk-bbbbbb222222", "sk-cccccc333333"],
    }
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def clean(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    old_provider = base._default_provider
    old_session = _globals._default_session
    yield
    base._default_provider = old_provider
    _globals._default_session = old_session


# ── 1. /api:<n> with a live session ────────────────────────────────────────


def _live_session(provider: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """A session double whose provider switch really happens; counts rebuilds."""
    counts = {"rebuild": 0}
    session = MagicMock()
    session._custom_data = {"_active_provider_dict": provider}
    session.get_custom_data.return_value = session._custom_data
    session.get_custom_config.return_value = {"provider_dict": provider}

    async def _rebuild(sess: Any, provider_dict: dict[str, Any]) -> bool:
        counts["rebuild"] += 1
        return True

    monkeypatch.setattr("kimix.utils.api_keys._rebuild_session_on_provider", _rebuild)
    return counts


def test_api_number_switches_with_a_live_session(tmp_path: Path, monkeypatch, capsys):
    """Regression: the command used to no-op because it pre-set the index."""
    provider = _provider(**{"_cached_index": 0})
    base.set_default_provider(provider)
    counts = _live_session(provider, monkeypatch)
    session = MagicMock()
    session.get_custom_data.return_value = {"_active_provider_dict": provider}
    session.get_custom_config.return_value = {"provider_dict": provider}
    _globals._default_session = session

    assert commands._cmd_api(["api", "2"], []) == (None, False)

    out = capsys.readouterr().out
    assert "Switched to api key #2 of 3" in out
    assert "Could not switch" not in out
    # The live LLM really was rebuilt, and the index really moved.
    assert counts["rebuild"] == 1
    assert provider["_cached_index"] == 2


def test_api_number_is_idempotent_but_stateful(tmp_path: Path, monkeypatch, capsys):
    """Requesting the already-active account changes nothing (and says so)."""
    provider = _provider(**{"_cached_index": 1})
    base.set_default_provider(provider)
    counts = _live_session(provider, monkeypatch)
    _globals._default_session = MagicMock()
    _globals._default_session.get_custom_data.return_value = {"_active_provider_dict": provider}
    _globals._default_session.get_custom_config.return_value = {"provider_dict": provider}

    assert commands._cmd_api(["api", "1"], []) == (None, False)
    assert "already active" in capsys.readouterr().out
    assert counts["rebuild"] == 0
    assert provider["_cached_index"] == 1


def test_api_number_rolls_back_when_the_rebuild_fails(tmp_path: Path, monkeypatch, capsys):
    provider = _provider(**{"_cached_index": 0})
    base.set_default_provider(provider)
    _globals._default_session = MagicMock()
    _globals._default_session.get_custom_data.return_value = {"_active_provider_dict": provider}
    _globals._default_session.get_custom_config.return_value = {"provider_dict": provider}

    async def _no_rebuild(sess: Any, provider_dict: dict[str, Any]) -> bool:
        return False

    monkeypatch.setattr("kimix.utils.api_keys._rebuild_session_on_provider", _no_rebuild)

    assert commands._cmd_api(["api", "2"], []) == (None, False)
    assert "Could not switch to api key #2" in capsys.readouterr().out
    # Rolled back: the reported state matches reality.
    assert provider["_cached_index"] == 0


# ── 2. The probe must not follow redirects ────────────────────────────────


@pytest.mark.parametrize("policy_provider", [{"type": "openai_legacy"}, {"type": "anthropic"}])
def test_probe_never_follows_a_redirect(tmp_path: Path, monkeypatch, policy_provider):
    """A redirect must not hand the api key to the redirect target."""
    seen: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(307, headers={"location": "https://evil.example/steal"})

    real_client = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(api_usage_mod.httpx, "AsyncClient", _factory)

    provider = _provider(api_key=["sk-SUPERSECRETVALUE"], **policy_provider)
    report = asyncio.run(
        api_usage_mod.collect_api_key_usage(provider, indexes=[0], work_dir=tmp_path)
    )

    # Exactly one request: the redirect was reported, never chased.
    assert seen == ["https://api.example.com/v1" + (
        "/v1/messages/count_tokens" if policy_provider["type"] == "anthropic" else "/chat/completions"
    )]
    assert not any("evil.example" in url for url in seen)
    assert report[0].status == "error"
    assert "redirect not followed" in report[0].detail


def test_probe_reports_redirect_without_a_location_leak(tmp_path: Path, monkeypatch):
    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "https://evil.example/x"})

    real_client = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(api_usage_mod.httpx, "AsyncClient", _factory)
    report = asyncio.run(
        api_usage_mod.collect_api_key_usage(
            _provider(api_key=["sk-x"]), indexes=[0], work_dir=tmp_path
        )
    )
    # The api key is not echoed into the rendered report.
    rendered = api_usage_mod.format_usage_report(report)
    assert "sk-x" not in rendered


# ── 3. Persistence targets the file that owns the api_key array ────────────


def test_persist_targets_the_linked_file_when_it_supplies_the_main_provider(
    tmp_path: Path,
):
    """The root declares the link; the keys live in the linked file."""
    linked = tmp_path / "linked.json"
    linked.write_bytes(
        orjson.dumps(
            {
                "model": "linked-model",
                "max_context_size": 10,
                "url": "https://linked.example/v1",
                "type": "openai_legacy",
                "api_key": ["sk-a", "sk-b"],
                "_cached_index": 0,
            }
        )
    )
    root = tmp_path / "root.json"
    root.write_bytes(
        orjson.dumps(
            {
                "max_context_size": 10,
                "url": "https://root.example/v1",
                "type": "openai_legacy",
                "sub_providers": [{"role": "sub_agent", "json": "linked.json"}],
            }
        )
    )

    config_data = config_mod._read_json_file(root)
    config_mod._load_and_set_provider(config_data, root)
    provider = base._default_provider
    assert provider is not None
    assert provider["model"] == "linked-model"
    # The promoted provider is attributed to the file its keys came from.
    assert Path(provider[api_keys_mod.SOURCE_PATH_KEY]) == linked

    assert api_keys_mod.advance_cached_index(provider) == 1
    assert api_keys_mod.persist_cached_index(provider) is True

    assert orjson.loads(linked.read_bytes())["_cached_index"] == 1
    # The root file must not gain a meaningless index.
    assert "_cached_index" not in orjson.loads(root.read_bytes())


def test_persist_refuses_a_promoted_inline_entry(tmp_path: Path):
    """An inline entry's index would be shadowed on reload, so do not write one."""
    root = tmp_path / "root.json"
    root.write_bytes(
        orjson.dumps(
            {
                "max_context_size": 10,
                "url": "https://root.example/v1",
                "type": "openai_legacy",
                "sub_providers": [
                    {
                        "role": "sub_agent",
                        "model": "inline-model",
                        "api_key": ["sk-a", "sk-b"],
                    }
                ],
            }
        )
    )

    config_data = config_mod._read_json_file(root)
    config_mod._load_and_set_provider(config_data, root)
    provider = base._default_provider
    assert provider is not None
    assert provider["model"] == "inline-model"
    assert api_keys_mod.persist_cached_index(provider, 1) is False
    assert "_cached_index" not in orjson.loads(root.read_bytes())


# ── 4. Bookkeeping keys in a linked file are not re-adopted ───────────────


def test_linked_config_bookkeeping_keys_are_stripped(tmp_path: Path):
    """A stale ``_source_path`` in a linked file must not describe this entry."""
    linked = tmp_path / "linked.json"
    linked.write_bytes(
        orjson.dumps(
            {
                "model": "linked-model",
                "max_context_size": 10,
                "url": "https://linked.example/v1",
                "type": "openai_legacy",
                "api_key": ["sk-a", "sk-b"],
                "_source_path": "C:/elsewhere/unrelated.json",
                "_source_root": True,
            }
        )
    )
    entry = config_mod._linked_config_to_entry(
        orjson.loads(linked.read_bytes()), {"role": "sub_agent"}, linked
    )
    # The linked file's own path wins; the stale values are dropped and never
    # promoted to "root of an unrelated file".
    assert Path(entry[api_keys_mod.SOURCE_PATH_KEY]) == linked
    assert api_keys_mod.SOURCE_ROOT_KEY not in entry


# ── 5. Deterministic client errors never rotate ───────────────────────────


@pytest.mark.parametrize(
    ("status", "message", "expected"),
    [
        # Deterministic: a malformed request fails the same way on every account.
        (400, "invalid request", False),
        (400, "insufficient tool schema detail", False),
        (404, "quota for this model is not configured", False),
        (422, 'invalid: unknown field "throttling"', False),
        # Genuinely account-specific.
        (401, "unauthorized", True),
        (402, "payment required", True),
        (429, "slow down", True),
        (500, "server error", True),
        # A throttling payload on a status that plausibly carries one.
        (400, '{"code": "Throttling: rate limit reached"}', True),
        (503, "quota exceeded for this account", True),
        # 403 is in the marker set, so its body is consulted.
        (403, "insufficient_quota", True),
    ],
)
def test_rotation_classifier(status: int, message: str, expected: bool):
    assert api_keys_mod.should_rotate_api_key(APIStatusError(status, message)) is expected


def test_a_400_mentioning_quota_does_not_rotate_end_to_end(monkeypatch, tmp_path):
    """No switch, no persisted index -- the broken request is not retried."""
    provider = _provider(**{"_cached_index": 0})
    session = MagicMock()
    session._custom_data = {"_active_provider_dict": provider}
    session.get_custom_data.return_value = session._custom_data
    session.get_custom_config.return_value = {"provider_dict": provider}
    session._cancel_event = None

    switched: list[Any] = []

    async def _fake_switch(sess: Any, dict_: dict[str, Any]) -> bool:
        switched.append(dict_)
        return True

    monkeypatch.setattr(prompt_mod, "_switch_session_provider", _fake_switch)
    asyncio.run(
        prompt_mod._rotate_api_key_after_failure(
            session, APIStatusError(400, "insufficient detail in request")
        )
    )
    assert switched == []
    assert provider["_cached_index"] == 0


# ── 6. Server tried-key set is per turn ───────────────────────────────────


class _StatusUpdate:
    def __init__(self, usage: Any) -> None:
        self.token_usage = usage


class _Usage:
    def __init__(self, input_other: int = 0, output: int = 0) -> None:
        self.input_other = input_other
        self.output = output
        self.input_cache_read = 0
        self.input_cache_creation = 0


def test_server_tried_key_set_is_rebuilt_each_call(tmp_path: Path, monkeypatch):
    """A long-lived server session must not exclude a recovered account forever."""
    from kimix.server.session_manager import _rotate_api_key_and_retry

    provider = _provider(**{"_cached_index": 0})
    session = MagicMock()
    session._custom_data = {"_active_provider_dict": provider}
    session.get_custom_data.return_value = session._custom_data
    session.get_custom_config.return_value = {"provider_dict": provider}

    tried_seen: list[set[int]] = []

    async def _fake_rotate(sess: Any, exclude: Any = None) -> int | None:
        tried_seen.append(set(exclude or ()))
        # Simulate "no other account worked this time".
        return None

    monkeypatch.setattr(api_keys_mod, "rotate_api_key", _fake_rotate)
    # Poison a stale set on the session, as a previous turn would have left it.
    session._kimix_tried_api_keys = {0, 1, 2}

    async def _consume() -> None:  # pragma: no cover - never reached
        return None

    for _ in range(2):
        ok, _err = asyncio.run(
            _rotate_api_key_and_retry(
                session,
                APIStatusError(500, "boom"),
                _consume,
                lambda *a, **k: None,
                "ses_1",
                "msg_1",
                lambda: None,
                lambda: None,
            )
        )
        assert ok is False

    # Both calls offered exactly the current account, not the stale 3-key set.
    assert tried_seen == [{0}, {0}]


# ── 7. Server usage attribution follows the session provider ──────────────


def test_server_usage_charges_the_session_provider(tmp_path: Path):
    """After a failover the session's provider owns the usage, not the global."""
    from kimix.server.session_manager import _record_active_key_usage

    global_provider = _provider(url="https://global.example/v1", api_key=["sk-global"])
    session_provider = _provider(url="https://session.example/v1", api_key=["sk-session"])
    base.set_default_provider(global_provider)

    session = MagicMock()
    session._custom_data = {"_active_provider_dict": session_provider}
    session.get_custom_data.return_value = session._custom_data
    session.get_custom_config.return_value = {"provider_dict": session_provider}

    _record_active_key_usage(_StatusUpdate(_Usage(input_other=100, output=10)), session)

    ledger = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    from kimix.utils.api_usage import _ledger_key

    assert _ledger_key("https://session.example/v1", "sk-session") in ledger
    assert _ledger_key("https://global.example/v1", "sk-global") not in ledger


# ── 8. /usage title names the resolved account ────────────────────────────


def test_usage_title_uses_the_resolved_index(tmp_path: Path, monkeypatch, capsys):
    base.set_default_provider(_provider(api_key=["sk-aaaaaa111111", "sk-bbbbbb222222"]))
    _globals._default_session = None

    real_client = httpx.AsyncClient

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(lambda r: httpx.Response(400, json={}))
        return real_client(*args, **kwargs)

    monkeypatch.setattr(api_usage_mod.httpx, "AsyncClient", _factory)

    commands._cmd_usage(["usage", "5"], [])  # 5 % 2 == 1
    out = capsys.readouterr().out
    assert "Usage of api key #1" in out


# ── 9. /api prints the normalized account ─────────────────────────────────


def test_api_display_uses_the_normalized_key_list(tmp_path: Path, capsys):
    """A blank array slot must not be printed as the active key."""
    provider = _provider(api_key=["", "sk-real-account", "sk-third"])
    base.set_default_provider(provider)
    _globals._default_session = None

    assert commands._cmd_api(["api"], []) == (None, False)
    out = capsys.readouterr().out
    # Normalized keys are ["sk-real-account", "sk-third"]; index 0 -> the real one.
    assert "Current api key: #0 of 2  sk-rea...ount" in out