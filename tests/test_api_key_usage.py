"""Tests for per-account usage accounting and the /usage, /api commands.

Covers:
  - ``api_usage.record_token_usage`` ledger accumulation (per endpoint+account)
  - ``api_usage.collect_api_key_usage`` (probing, index selection, modulo)
  - ``api_usage.format_usage_report`` rendering
  - the openai / anthropic probe policies (HTTP-level, mocked transport)
  - ``commands._cmd_usage`` / ``commands._cmd_api`` (incl. ``:<number>`` forms)
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import httpx
import orjson
import pytest

import kimix.base as base
import kimix.utils._globals as _globals
from kimix.utils import api_keys as api_keys_mod
from kimix.utils import api_usage as api_usage_mod
from kimix.utils import config as config_mod
from kimix.cli_impl import commands


# ── Helpers ────────────────────────────────────────────────────────────────


class _TokenUsage:
    """Stand-in for ``kosong.chat_provider.TokenUsage``."""

    def __init__(
        self,
        input_other: int = 0,
        output: int = 0,
        input_cache_read: int = 0,
        input_cache_creation: int = 0,
    ) -> None:
        self.input_other = input_other
        self.output = output
        self.input_cache_read = input_cache_read
        self.input_cache_creation = input_cache_creation


def _provider(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": "test-model",
        "max_context_size": 100000,
        "url": "https://api.example.com/v1",
        "type": "openai_legacy",
        "api_key": ["sk-aaaaaa111111", "sk-bbbbbb222222"],
    }
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Run every test in its own work dir with clean provider globals."""
    monkeypatch.chdir(tmp_path)
    old_provider = base._default_provider
    old_session = _globals._default_session
    yield
    base._default_provider = old_provider
    _globals._default_session = old_session


# ── Ledger ─────────────────────────────────────────────────────────────────


def test_record_token_usage_accumulates_per_account(tmp_path: Path):
    provider = _provider(**{"_cached_index": 0})

    first = api_usage_mod.record_token_usage(
        provider,
        token_usage=_TokenUsage(input_other=100, output=20, input_cache_read=7),
        stream_seconds=1.5,
        tokens_per_second=13.3,
        now=1000.0,
        work_dir=tmp_path,
    )
    assert first is not None
    assert first.input_tokens == 100
    assert first.output_tokens == 20
    assert first.cache_read_tokens == 7
    assert first.steps == 1
    assert first.total_tokens == 120
    assert first.input_all == 107

    # A second step on a *different* account must not touch the first's record.
    provider["_cached_index"] = 1
    second = api_usage_mod.record_token_usage(
        provider,
        token_usage=_TokenUsage(input_other=50, output=5),
        now=2000.0,
        work_dir=tmp_path,
    )
    assert second is not None and second.index == 1
    assert second.input_tokens == 50

    # Back to account 0: its counters add up.
    provider["_cached_index"] = 0
    again = api_usage_mod.record_token_usage(
        provider,
        token_usage=_TokenUsage(input_other=10, output=2),
        now=3000.0,
        work_dir=tmp_path,
    )
    assert again is not None
    assert again.input_tokens == 110
    assert again.output_tokens == 22
    assert again.steps == 2
    assert again.last_used_at == 3000.0


def test_record_token_usage_ignores_missing_usage():
    assert api_usage_mod.record_token_usage(_provider(), token_usage=None) is None


def test_record_token_usage_ignores_zero_usage(tmp_path: Path):
    provider = _provider()
    assert api_usage_mod.record_token_usage(
        provider, token_usage=_TokenUsage(), work_dir=tmp_path
    ) is None


def test_record_token_usage_without_keys(tmp_path: Path):
    assert api_usage_mod.record_token_usage(
        {"url": "https://x/v1"}, token_usage=_TokenUsage(input_other=1), work_dir=tmp_path
    ) is None


def test_ledger_is_keyed_by_endpoint_and_account(tmp_path: Path):
    a = _provider(url="https://one.example/v1", api_key=["sk-1"])
    b = _provider(url="https://two.example/v1", api_key=["sk-1"])
    api_usage_mod.record_token_usage(a, token_usage=_TokenUsage(input_other=9), work_dir=tmp_path)
    api_usage_mod.record_token_usage(b, token_usage=_TokenUsage(input_other=4), work_dir=tmp_path)

    data = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    assert len(data) == 2
    # The raw api key is never stored as a key.
    assert all("sk-1" not in key for key in data)


def test_ledger_survives_corrupt_file(tmp_path: Path):
    path = api_usage_mod.ledger_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("<<<not json>>>", encoding="utf-8")
    record = api_usage_mod.record_token_usage(
        _provider(), token_usage=_TokenUsage(input_other=5), work_dir=tmp_path
    )
    assert record is not None and record.input_tokens == 5


# ── collect / format ───────────────────────────────────────────────────────


def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _boom(*args: Any, **kwargs: Any):
        raise AssertionError("network probe must not run")

    monkeypatch.setattr(api_usage_mod, "_probe_one", _boom)


def test_collect_without_probe_reports_ledger_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _no_network(monkeypatch)
    provider = _provider(**{"_cached_index": 1})
    api_usage_mod.record_token_usage(
        provider, token_usage=_TokenUsage(input_other=30, output=3), work_dir=tmp_path
    )

    report = asyncio.run(collect(provider, probe=False, work_dir=tmp_path))
    assert [item.index for item in report] == [0, 1]
    assert all(item.status == "unknown" for item in report)
    assert report[1].active is True and report[0].active is False
    assert report[1].ledger.input_tokens == 30
    assert report[0].ledger.steps == 0


async def collect(provider: dict[str, Any], **kwargs: Any):
    return await api_usage_mod.collect_api_key_usage(provider, **kwargs)


def test_collect_specific_index_is_reduced_modulo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _no_network(monkeypatch)
    report = asyncio.run(collect(_provider(), indexes=[3], probe=False, work_dir=tmp_path))
    assert [item.index for item in report] == [1]


def test_collect_specific_index_accepts_out_of_range_and_dedupes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _no_network(monkeypatch)
    report = asyncio.run(collect(_provider(), indexes=[1, 3, 1], probe=False, work_dir=tmp_path))
    assert [item.index for item in report] == [1]


def test_collect_returns_empty_without_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _no_network(monkeypatch)
    assert asyncio.run(collect({"url": "https://x/v1"}, work_dir=tmp_path)) == []


def test_format_report_lists_every_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _no_network(monkeypatch)
    provider = _provider(**{"_cached_index": 0})
    api_usage_mod.record_token_usage(
        provider,
        token_usage=_TokenUsage(input_other=1234, output=56, input_cache_read=10),
        tokens_per_second=42.0,
        work_dir=tmp_path,
    )
    report = asyncio.run(collect(provider, probe=False, work_dir=tmp_path))
    text = api_usage_mod.format_usage_report(report)

    assert "API keys: 2" in text
    assert "active: #0" in text
    assert "_cached_index=0" in text
    assert "* #0 sk-aaa...1111" in text
    assert "  #1 sk-bbb...2222" in text
    assert "not probed" in text
    assert "steps 1" in text
    assert "in 1.2K" in text
    assert "out 56" in text
    assert "cache-read 10" in text
    assert "last 42.0 tok/s" in text
    assert "network probe skipped" in text


def test_format_report_without_keys():
    assert api_usage_mod.format_usage_report([]) == "No api keys configured for the current provider."


# ── Probe policies (mocked transport) ──────────────────────────────────────


def _patch_transport(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[httpx.Request]:
    """Route the probe's AsyncClient through an in-process mock transport."""
    seen: list[httpx.Request] = []
    real_client = httpx.AsyncClient

    def _handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def _factory(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = httpx.MockTransport(_handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(api_usage_mod.httpx, "AsyncClient", _factory)
    return seen


def test_probe_openai_policy_uses_an_empty_chat_completion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The OpenAI policy authenticates with a zero-token chat completion.

    ``GET /models`` is not an auth check: api.commandcode.ai serves its
    catalogue publicly and answers 200 for an invalid token (verified live).
    """
    seen = _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(
            400,
            json={"error": {"type": "invalid_request_error"}},
            headers={"x-ratelimit-remaining-requests": "17"},
        ),
    )
    provider = _provider(api_key=["sk-aaaaaa111111"])
    report = asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))

    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert str(seen[0].url) == "https://api.example.com/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer sk-aaaaaa111111"
    # A rejected-but-parsed body means the credentials were accepted.
    assert orjson.loads(seen[0].content)["messages"] == []
    assert report[0].status == "live"
    assert report[0].policy == "openai"
    assert report[0].limits == {"x-ratelimit-remaining-requests": "17"}


def test_probe_openai_policy_sends_opencode_session_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """opencode gateways reject a sessionless request before checking auth."""
    seen = _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))
    provider = _provider(api_key=["sk-aaaaaa111111"], custom_provider_feature="opencode")
    asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    session_id = seen[0].headers["x-opencode-session"]
    assert len(session_id) == 32


def test_probe_openai_policy_sends_opencode_header_for_legacy_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen = _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))
    provider = _provider(api_key=["sk-aaaaaa111111"], opencode=True)
    asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    session_id = seen[0].headers["x-opencode-session"]
    assert len(session_id) == 32


def test_probe_openai_policy_sends_command_code_session_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Command Code gateways reject a sessionless request with 400."""
    seen = _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))
    provider = _provider(api_key=["user_aaaaaa111111"], custom_provider_feature="command_code")
    asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    session_id = seen[0].headers["commandcode-session-id"]
    assert len(session_id) == 32


def test_probe_openai_without_custom_provider_feature_omits_session_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    seen = _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))
    asyncio.run(collect(_provider(api_key=["sk-aaaaaa111111"]), work_dir=tmp_path, indexes=[0]))
    assert "x-opencode-session" not in seen[0].headers
    assert "commandcode-session-id" not in seen[0].headers


def test_probe_anthropic_policy_uses_count_tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    seen = _patch_transport(
        monkeypatch,
        lambda request: httpx.Response(200, json={"input_tokens": 84}),
    )
    provider = _provider(
        type="anthropic",
        url="https://anthropic.example/apps/anthropic",
        api_key=["sk-ant-aaaaaaaa"],
    )
    report = asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))

    assert len(seen) == 1
    assert seen[0].method == "POST"
    assert str(seen[0].url) == "https://anthropic.example/apps/anthropic/v1/messages/count_tokens"
    assert seen[0].headers["x-api-key"] == "sk-ant-aaaaaaaa"
    assert report[0].policy == "anthropic"
    assert report[0].status == "live"
    assert "prompt would use 84 tokens" in report[0].detail


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, "auth_error"),
        (403, "auth_error"),
        (429, "rate_limited"),
        (402, "quota_exceeded"),
        (500, "error"),
        (404, "error"),
    ],
)
def test_probe_maps_status_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, expected: str
):
    _patch_transport(monkeypatch, lambda request: httpx.Response(status, text="x"))
    provider = _provider(api_key=["sk-aaaaaa111111"])
    report = asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    assert report[0].status == expected


@pytest.mark.parametrize("status", [400, 422])
def test_openai_policy_treats_validated_but_rejected_body_as_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int
):
    _patch_transport(monkeypatch, lambda request: httpx.Response(status, json={}))
    report = asyncio.run(
        collect(_provider(api_key=["sk-aaaaaa111111"]), work_dir=tmp_path, indexes=[0])
    )
    assert report[0].status == "live"


def test_anthropic_policy_does_not_treat_400_as_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Only the OpenAI policy gets the 400-means-authenticated shortcut."""
    _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))
    provider = _provider(type="anthropic", api_key=["sk-aaaaaa111111"])
    report = asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    assert report[0].status == "error"


def test_probe_reports_unreachable_on_transport_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    def _raise(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    _patch_transport(monkeypatch, _raise)
    provider = _provider(api_key=["sk-aaaaaa111111"])
    report = asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    assert report[0].status == "unreachable"
    assert "ConnectError" in report[0].detail


def test_probe_skips_without_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """No endpoint means no probe at all -- and never a network call."""
    seen = _patch_transport(monkeypatch, lambda request: httpx.Response(200))
    provider = _provider(api_key=["sk-aaaaaa111111"])
    provider.pop("url")
    provider.pop("base_url", None)
    report = asyncio.run(collect(provider, work_dir=tmp_path, indexes=[0]))
    assert seen == []
    assert report[0].status == "skipped"
    assert "no endpoint" in report[0].detail


def test_usage_policy_mapping():
    assert api_usage_mod._usage_policy("anthropic") == "anthropic"
    assert api_usage_mod._usage_policy("ANTHROPIC") == "anthropic"
    assert api_usage_mod._usage_policy("openai_legacy") == "openai"
    assert api_usage_mod._usage_policy("openai_responses") == "openai"
    assert api_usage_mod._usage_policy("weird-type") == "openai"


# ── /usage and /api commands ───────────────────────────────────────────────


def _capture(capsys: pytest.CaptureFixture[str]) -> str:
    return capsys.readouterr().out


def test_usage_without_provider(capsys: pytest.CaptureFixture[str]):
    base.set_default_provider(None)
    _globals._default_session = None
    assert commands._cmd_usage(["usage"], []) == (None, False)
    assert "No provider config loaded" in _capture(capsys)


def test_usage_lists_all_accounts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    provider = _provider(**{"_cached_index": 0})
    base.set_default_provider(provider)
    _globals._default_session = None
    _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))

    assert commands._cmd_usage(["usage"], []) == (None, False)
    out = _capture(capsys)
    assert "API keys: 2" in out
    assert "* #0 sk-aaa...1111" in out
    assert "  #1 sk-bbb...2222" in out
    # Both accounts were probed -> both report the live status.
    assert out.count("usable") == 2


def test_usage_with_number_returns_one_account(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    provider = _provider()
    base.set_default_provider(provider)
    _globals._default_session = None
    seen = _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))

    assert commands._cmd_usage(["usage", "1"], []) == (None, False)
    out = _capture(capsys)
    assert "Usage of api key #1" in out
    assert "#1 sk-bbb...2222" in out
    # Only the requested account is listed and probed.
    assert "#0 sk-aaa" not in out
    assert len(seen) == 1


def test_usage_number_is_reduced_modulo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    """An out-of-range number wraps, and the title names the *resolved* account."""
    base.set_default_provider(_provider())
    _globals._default_session = None
    _patch_transport(monkeypatch, lambda request: httpx.Response(400, json={}))

    assert commands._cmd_usage(["usage", "3"], []) == (None, False)
    out = _capture(capsys)
    # 3 % 2 == 1: the title and the single row must agree on #1.
    assert "Usage of api key #1" in out
    assert "Usage of api key #3" not in out
    assert "#1 sk-bbb...2222" in out
    assert "#0 sk-aaa" not in out


def test_usage_rejects_non_numeric_argument(capsys):
    base.set_default_provider(_provider())
    _globals._default_session = None
    assert commands._cmd_usage(["usage", "abc"], []) == (None, False)
    assert "Command must be /usage or /usage:<number>" in _capture(capsys)


def test_usage_falls_back_to_ledger_when_probe_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
):
    provider = _provider()
    base.set_default_provider(provider)
    _globals._default_session = None

    calls: list[bool] = []
    real_collect = api_usage_mod.collect_api_key_usage

    async def _flaky(provider_dict: Any, **kwargs: Any):
        calls.append(bool(kwargs.get("probe", True)))
        if kwargs.get("probe", True):
            raise RuntimeError("probe exploded")
        return await real_collect(provider_dict, **kwargs)

    monkeypatch.setattr(api_usage_mod, "collect_api_key_usage", _flaky)

    assert commands._cmd_usage(["usage"], []) == (None, False)
    out = _capture(capsys)
    assert calls == [True, False]
    assert "usage probe failed" in out.lower()
    assert "not probed" in out


def test_api_without_provider(capsys):
    base.set_default_provider(None)
    _globals._default_session = None
    assert commands._cmd_api(["api"], []) == (None, False)
    assert "No provider config loaded" in _capture(capsys)


def test_api_single_key_explains_arrays(capsys):
    base.set_default_provider(_provider(api_key="sk-single"))
    _globals._default_session = None
    assert commands._cmd_api(["api"], []) == (None, False)
    assert "declares a single api key" in _capture(capsys)


def test_api_prints_current_key(tmp_path: Path, capsys):
    provider = _provider(**{"_cached_index": 1})
    base.set_default_provider(provider)
    _globals._default_session = None

    assert commands._cmd_api(["api"], []) == (None, False)
    out = _capture(capsys)
    assert "Current api key: #1 of 2" in out
    assert "sk-bbb...2222" in out
    assert "_cached_index=1" in out


def test_api_switches_index_without_a_session(tmp_path: Path, capsys, monkeypatch):
    """No live session: only the persisted index changes."""
    config_path = tmp_path / "provider.json"
    data = _provider(**{"_cached_index": 0})
    config_path.write_bytes(orjson.dumps(data))
    provider = config_mod._read_json_file(config_path)
    config_mod._mark_root_provider_source(provider, config_path)
    base.set_default_provider(provider)
    _globals._default_session = None

    assert commands._cmd_api(["api", "1"], []) == (None, False)
    assert "Switched to api key #1 of 2" in _capture(capsys)
    assert provider["_cached_index"] == 1
    assert orjson.loads(config_path.read_bytes())["_cached_index"] == 1


def test_api_switch_is_idempotent(tmp_path: Path, capsys):
    provider = _provider(**{"_cached_index": 1})
    base.set_default_provider(provider)
    _globals._default_session = None

    assert commands._cmd_api(["api", "1"], []) == (None, False)
    assert "already active" in _capture(capsys)


def test_api_rejects_bad_number(tmp_path: Path, capsys):
    base.set_default_provider(_provider())
    _globals._default_session = None
    assert commands._cmd_api(["api", "x"], []) == (None, False)
    assert "non-negative integer" in _capture(capsys)


def test_api_rolls_back_when_live_switch_fails(tmp_path: Path, capsys, monkeypatch):
    provider = _provider(**{"_cached_index": 0})
    base.set_default_provider(provider)
    _globals._default_session = MagicMock()

    async def _no(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(api_keys_mod, "activate_api_key", _no)

    assert commands._cmd_api(["api", "1"], []) == (None, False)
    assert "Could not switch to api key #1" in _capture(capsys)
    assert provider["_cached_index"] == 0


def test_api_uses_live_session_provider(monkeypatch, capsys):
    """The session's active provider wins over the process-wide default."""
    default_provider = _provider(**{"_cached_index": 0})
    live_provider = _provider(**{"_cached_index": 2, "model": "live-model"})
    base.set_default_provider(default_provider)
    session = MagicMock()
    _globals._default_session = session
    monkeypatch.setattr(
        "kimix.utils.prompting._get_active_provider_dict", lambda s: live_provider
    )

    assert commands._cmd_api(["api"], []) == (None, False)
    out = _capture(capsys)
    assert "Current api key: #0 of 2" in out
    assert "_cached_index=2" in out


def test_parse_api_key_number():
    assert commands._parse_api_key_number(None) is None
    assert commands._parse_api_key_number("") is None
    assert commands._parse_api_key_number("0") == 0
    assert commands._parse_api_key_number(" 3 ") == 3
    assert commands._parse_api_key_number("-1") is None
    assert commands._parse_api_key_number("x") is None


def test_commands_are_registered():
    assert commands._command_map["api"] is commands._cmd_api
    assert commands._command_map["usage"] is commands._cmd_usage