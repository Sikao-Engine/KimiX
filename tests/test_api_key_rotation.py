"""Tests for multi-account ``api_key`` arrays and ``_cached_index`` rotation.

Covers:
  - ``api_keys.normalize_api_keys`` / ``api_keys`` / ``api_key_count``
  - ``resolve_index`` modulo semantics (``_cached_index`` may be out of bounds)
  - ``_resolve_api_key`` in ``kimix.utils.config`` selecting the active element
  - ``persist_cached_index`` writing only ``_cached_index`` back into the JSON
  - ``advance_cached_index`` / ``set_cached_index`` / ``activate_api_key``
  - ``rotate_api_key`` skipping excluded accounts
  - ``should_rotate_api_key`` classification
  - source-path bookkeeping (root vs inline sub-provider)
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest

import kimix.base as base
from kimix.utils import api_keys as api_keys_mod
from kimix.utils import config as config_mod


# ── Helpers ────────────────────────────────────────────────────────────────


def _provider(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": "test-model",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": ["sk-a", "sk-b", "sk-c"],
    }
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def restore_globals():
    old_provider = base._default_provider
    old_sub = base._default_sub_providers
    yield
    base._default_provider = old_provider
    base._default_sub_providers = old_sub


# ── Normalization ──────────────────────────────────────────────────────────


def test_normalize_single_string():
    assert api_keys_mod.normalize_api_keys("sk-only") == ["sk-only"]


def test_normalize_list_drops_blank_and_non_strings():
    assert api_keys_mod.normalize_api_keys(["sk-a", "", "  ", None, 5, "sk-b"]) == ["sk-a", "sk-b"]


def test_normalize_none_and_unknown_types():
    assert api_keys_mod.normalize_api_keys(None) == []
    assert api_keys_mod.normalize_api_keys({"a": 1}) == []
    assert api_keys_mod.normalize_api_keys(42) == []


def test_api_key_count_and_keys():
    assert api_keys_mod.api_key_count(_provider()) == 3
    assert api_keys_mod.api_key_count(_provider(api_key="sk-one")) == 1
    assert api_keys_mod.api_key_count({}) == 0
    assert api_keys_mod.api_keys({"api_key": "sk-x"}) == ["sk-x"]


# ── Index resolution (modulo semantics) ────────────────────────────────────


@pytest.mark.parametrize(
    ("cached", "expected"),
    [(0, 0), (1, 1), (2, 2), (3, 0), (4, 1), (100, 1), (-1, 2), (-4, 2)],
)
def test_resolve_index_is_modulo_of_key_count(cached: int, expected: int):
    provider = _provider(**{"_cached_index": cached})
    assert api_keys_mod.resolve_index(provider) == expected


def test_resolve_index_without_keys_is_zero():
    assert api_keys_mod.resolve_index({}) == 0
    assert api_keys_mod.resolve_index({"api_key": []}) == 0


def test_active_api_key_follows_cached_index():
    assert api_keys_mod.active_api_key(_provider(**{"_cached_index": 4})) == "sk-b"
    assert api_keys_mod.active_api_key(_provider()) == "sk-a"
    assert api_keys_mod.active_api_key({"api_key": "sk-single"}) == "sk-single"
    assert api_keys_mod.active_api_key({}) == ""


def test_cached_index_accepts_string_and_rejects_bools():
    assert api_keys_mod.cached_index({"_cached_index": "7"}) == 7
    assert api_keys_mod.cached_index({"_cached_index": "nope"}) == 0
    assert api_keys_mod.cached_index({"_cached_index": True}) == 0
    assert api_keys_mod.cached_index({"_cached_index": None}) == 0


def test_mask_api_key_hides_the_secret():
    masked = api_keys_mod.mask_api_key("sk-0123456789abcdef")
    assert masked == "sk-012...cdef"
    assert "456789" not in masked
    assert api_keys_mod.mask_api_key("") == "<empty>"
    assert api_keys_mod.mask_api_key("short") == "sh***"


# ── `_resolve_api_key` integration ─────────────────────────────────────────


def test_resolve_api_key_picks_array_element():
    provider = _provider(**{"_cached_index": 1})
    assert config_mod._resolve_api_key(provider) == "sk-b"


def test_resolve_api_key_supports_legacy_string():
    assert config_mod._resolve_api_key(_provider(api_key="sk-legacy")) == "sk-legacy"


def test_resolve_api_key_falls_back_to_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("KIMI_API_KEY", "sk-from-env")
    assert config_mod._resolve_api_key(_provider(api_key=None)) == "sk-from-env"


def test_build_llm_provider_uses_active_element():
    provider = config_mod._build_llm_provider(_provider(**{"_cached_index": 2}))
    assert provider.api_key.get_secret_value() == "sk-c"


def test_cached_index_is_a_recognized_provider_key():
    recognized = config_mod._get_config_recognized_keys()
    assert {"_cached_index", "_source_path", "_source_root"} <= recognized


# ── Persistence into the source JSON ───────────────────────────────────────


def _write_config(path: Path, **overrides: Any) -> dict[str, Any]:
    data = _provider(**overrides)
    path.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
    return data


def test_persist_writes_only_cached_index(tmp_path: Path):
    path = tmp_path / "provider.json"
    data = _write_config(path, **{"_comment": "hand written"})
    data[api_keys_mod.SOURCE_PATH_KEY] = str(path)
    data[api_keys_mod.SOURCE_ROOT_KEY] = True

    assert api_keys_mod.persist_cached_index(data, 2) is True

    written = orjson.loads(path.read_bytes())
    assert written["_cached_index"] == 2
    # Everything else, including the array and the comment key, is preserved.
    assert written["api_key"] == ["sk-a", "sk-b", "sk-c"]
    assert written["_comment"] == "hand written"
    assert written["url"] == "https://api.example.com/v1"


def test_persist_normalizes_out_of_bounds_index(tmp_path: Path):
    path = tmp_path / "provider.json"
    data = _write_config(path)
    data[api_keys_mod.SOURCE_PATH_KEY] = str(path)
    data[api_keys_mod.SOURCE_ROOT_KEY] = True

    assert api_keys_mod.persist_cached_index(data, 7) is True
    assert orjson.loads(path.read_bytes())["_cached_index"] == 1
    # The in-memory dict is normalized too, so the two never disagree.
    assert data["_cached_index"] == 1


def test_persist_skips_inline_sub_provider(tmp_path: Path):
    """An inline sub-provider must not overwrite the root provider's index."""
    path = tmp_path / "provider.json"
    data = _write_config(path)
    data[api_keys_mod.SOURCE_PATH_KEY] = str(path)
    # No SOURCE_ROOT_KEY: this entry is a sub_provider sharing the file.
    assert api_keys_mod.persist_cached_index(data, 2) is False
    assert "_cached_index" not in orjson.loads(path.read_bytes())


def test_persist_without_source_path_is_memory_only():
    assert api_keys_mod.persist_cached_index(_provider(), 1) is False


def test_persist_survives_missing_file(tmp_path: Path):
    data = _provider(**{api_keys_mod.SOURCE_PATH_KEY: str(tmp_path / "nope.json")})
    data[api_keys_mod.SOURCE_ROOT_KEY] = True
    assert api_keys_mod.persist_cached_index(data, 1) is False


def test_persist_survives_corrupt_json(tmp_path: Path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")
    data = _provider(**{api_keys_mod.SOURCE_PATH_KEY: str(path)})
    data[api_keys_mod.SOURCE_ROOT_KEY] = True
    assert api_keys_mod.persist_cached_index(data, 1) is False


def test_mark_root_provider_source_tags_the_file():
    config_data: dict[str, Any] = {}
    config_mod._mark_root_provider_source(config_data, Path("C:/x/p.json"))
    assert config_data[api_keys_mod.SOURCE_ROOT_KEY] is True
    assert config_data[api_keys_mod.SOURCE_PATH_KEY].endswith("p.json")


def test_mark_root_provider_source_clears_without_a_backing_file():
    """An in-memory provider (``--config-json``) must not keep a stale path."""
    config_data: dict[str, Any] = {api_keys_mod.SOURCE_PATH_KEY: "C:/stale.json"}
    config_mod._mark_root_provider_source(config_data, None)
    assert api_keys_mod.SOURCE_PATH_KEY not in config_data
    assert api_keys_mod.SOURCE_ROOT_KEY not in config_data


def test_mark_root_provider_source_keeps_an_entries_own_origin(tmp_path: Path):
    """A promoted linked provider persists into the file its keys came from."""
    linked = tmp_path / "linked.json"
    config_data: dict[str, Any] = {api_keys_mod.SOURCE_PATH_KEY: str(linked)}
    config_mod._mark_root_provider_source(config_data, tmp_path / "root.json")
    assert config_data[api_keys_mod.SOURCE_PATH_KEY] == str(linked)
    assert config_data[api_keys_mod.SOURCE_ROOT_KEY] is True


def test_mark_root_provider_source_refuses_a_promoted_inline_entry():
    """Keys from an inline entry in the same file cannot be persisted usefully."""
    config_data: dict[str, Any] = {"_promoted_inline": True}
    config_mod._mark_root_provider_source(config_data, Path("C:/x/root.json"))
    assert api_keys_mod.SOURCE_PATH_KEY not in config_data
    assert api_keys_mod.SOURCE_ROOT_KEY not in config_data
    assert "_promoted_inline" not in config_data


def test_source_keys_are_not_inherited_by_sub_providers():
    assert {"_source_path", "_source_root"} <= config_mod._SUB_PROVIDER_NO_INHERIT_KEYS


def test_load_and_set_provider_registers_source_path(tmp_path: Path):
    path = tmp_path / "provider.json"
    _write_config(path)
    config_data = config_mod._read_json_file(path)
    config_mod._load_and_set_provider(config_data, path)

    provider = base._default_provider
    assert provider is not None
    assert provider[api_keys_mod.SOURCE_ROOT_KEY] is True
    assert Path(provider[api_keys_mod.SOURCE_PATH_KEY]) == path.resolve()


# ── Index mutation helpers ─────────────────────────────────────────────────


def test_set_cached_index_stores_positive_modulo():
    provider = _provider()
    assert api_keys_mod.set_cached_index(provider, 4) == 1
    assert provider["_cached_index"] == 1
    assert api_keys_mod.set_cached_index(provider, -1) == 2


def test_set_cached_index_without_keys_is_zero():
    provider: dict[str, Any] = {}
    assert api_keys_mod.set_cached_index(provider, 5) == 0
    assert provider["_cached_index"] == 0


def test_advance_cached_index_wraps():
    provider = _provider(**{"_cached_index": 2})
    assert api_keys_mod.advance_cached_index(provider) == 0
    assert provider["_cached_index"] == 0


# ── Rotation policy ────────────────────────────────────────────────────────


@pytest.mark.parametrize("status", [401, 402, 403, 408, 429, 500, 502, 503, 504, 529])
def test_should_rotate_on_retryable_status(status: int):
    from kosong.chat_provider import APIStatusError

    assert api_keys_mod.should_rotate_api_key(APIStatusError(status, "boom")) is True


@pytest.mark.parametrize("status", [400, 404, 422])
def test_should_not_rotate_on_deterministic_client_error(status: int):
    from kosong.chat_provider import APIStatusError

    assert api_keys_mod.should_rotate_api_key(APIStatusError(status, "invalid request")) is False


def test_should_rotate_on_throttling_payload_with_other_status():
    from kosong.chat_provider import APIStatusError

    error = APIStatusError(400, '{"code": "Throttling: rate limit reached"}')
    assert api_keys_mod.should_rotate_api_key(error) is True


def test_should_rotate_on_connection_error_and_timeout():
    from kosong.chat_provider import APIConnectionError, APITimeoutError

    assert api_keys_mod.should_rotate_api_key(APIConnectionError("reset")) is True
    assert api_keys_mod.should_rotate_api_key(APITimeoutError("slow")) is True
    assert api_keys_mod.should_rotate_api_key(TimeoutError()) is True


def test_should_rotate_walks_the_cause_chain():
    from kosong.chat_provider import APIStatusError

    wrapped = RuntimeError("provider failed")
    wrapped.__cause__ = APIStatusError(429, "slow down")
    assert api_keys_mod.should_rotate_api_key(wrapped) is True


def test_should_not_rotate_without_error_or_for_plain_exception():
    assert api_keys_mod.should_rotate_api_key(None) is False
    assert api_keys_mod.should_rotate_api_key(ValueError("nope")) is False


# ── activate / rotate against a fake session ───────────────────────────────


def _fake_session(provider: dict[str, Any]) -> Any:
    """A session double whose LLM can be rebuilt by ``_switch_session_provider``."""
    runtime = MagicMock()
    runtime.llm = MagicMock()
    runtime.config = MagicMock()
    runtime.oauth = None
    soul = MagicMock()
    soul.runtime = runtime
    cli = MagicMock()
    cli.soul = soul
    cli.session.id = "fake"
    session = MagicMock()
    session._cli = cli
    session.get_custom_data.return_value = {"_active_provider_dict": provider}
    session.get_custom_config.return_value = {"provider_dict": provider}
    session._closed = False
    return session


def test_activate_api_key_rebuilds_and_persists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path / "provider.json"
    data = _write_config(path)
    provider = dict(data)
    provider[api_keys_mod.SOURCE_PATH_KEY] = str(path)
    provider[api_keys_mod.SOURCE_ROOT_KEY] = True
    session = _fake_session(provider)

    switched: list[dict[str, Any]] = []

    async def _fake_switch(sess: Any, provider_dict: dict[str, Any]) -> bool:
        switched.append(dict(provider_dict))
        return True

    monkeypatch.setattr("kimix.utils.prompting._switch_session_provider", _fake_switch)

    assert asyncio.run(api_keys_mod.activate_api_key(session, 2)) is True
    assert provider["_cached_index"] == 2
    assert switched and switched[-1]["api_key"] == provider["api_key"]
    assert orjson.loads(path.read_bytes())["_cached_index"] == 2


def test_activate_api_key_restores_index_when_switch_fails(monkeypatch: pytest.MonkeyPatch):
    provider = _provider(**{"_cached_index": 0})
    session = _fake_session(provider)

    async def _fake_switch(sess: Any, provider_dict: dict[str, Any]) -> bool:
        return False

    monkeypatch.setattr("kimix.utils.prompting._switch_session_provider", _fake_switch)

    assert asyncio.run(api_keys_mod.activate_api_key(session, 2)) is False
    # Rolled back: a failed switch must never leave a bogus rotation behind.
    assert provider["_cached_index"] == 0


def test_activate_api_key_is_noop_with_a_single_key(monkeypatch: pytest.MonkeyPatch):
    provider = _provider(api_key="sk-single")
    session = _fake_session(provider)
    assert asyncio.run(api_keys_mod.activate_api_key(session, 1)) is False


def test_rotate_api_key_moves_to_the_next_account(monkeypatch: pytest.MonkeyPatch):
    provider = _provider(**{"_cached_index": 0})
    session = _fake_session(provider)

    async def _fake_switch(sess: Any, provider_dict: dict[str, Any]) -> bool:
        return True

    monkeypatch.setattr("kimix.utils.prompting._switch_session_provider", _fake_switch)

    assert asyncio.run(api_keys_mod.rotate_api_key(session)) == 1
    assert provider["_cached_index"] == 1


def test_rotate_api_key_skips_excluded_accounts(monkeypatch: pytest.MonkeyPatch):
    provider = _provider(**{"_cached_index": 0})
    session = _fake_session(provider)

    async def _fake_switch(sess: Any, provider_dict: dict[str, Any]) -> bool:
        return True

    monkeypatch.setattr("kimix.utils.prompting._switch_session_provider", _fake_switch)

    # Account 1 already failed during this request: go straight to 2.
    assert asyncio.run(api_keys_mod.rotate_api_key(session, exclude={1})) == 2
    assert provider["_cached_index"] == 2


def test_rotate_api_key_returns_none_when_all_excluded(monkeypatch: pytest.MonkeyPatch):
    provider = _provider(**{"_cached_index": 0})
    session = _fake_session(provider)

    async def _fake_switch(sess: Any, provider_dict: dict[str, Any]) -> bool:
        return True

    monkeypatch.setattr("kimix.utils.prompting._switch_session_provider", _fake_switch)

    assert asyncio.run(api_keys_mod.rotate_api_key(session, exclude={1, 2})) is None
    assert provider["_cached_index"] == 0


def test_rotate_api_key_returns_none_for_single_key(monkeypatch: pytest.MonkeyPatch):
    provider = _provider(api_key=["sk-only"])
    session = _fake_session(provider)
    assert asyncio.run(api_keys_mod.rotate_api_key(session)) is None