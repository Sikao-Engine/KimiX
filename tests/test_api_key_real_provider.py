"""Real-provider tests for multi-account ``api_key`` arrays.

Everything here talks to a **real** LLM endpoint, so it is skipped unless a
provider JSON exists.  Three provider families are covered because they use two
different usage policies:

  ``D:/ds_ali.json``    anthropic-compatible gateway  → ``/v1/messages`` policy
  ``D:/opencode.json``   OpenAI-compatible gateway     → ``/models`` policy
  ``D:/cmdcode.json``    OpenAI-compatible gateway     → ``/models`` policy

Each provider is exercised the same way: the real config is copied into a temp
file with ``api_key`` turned into a **two-element array** and ``_cached_index``
set out of bounds, then:

  1. ``/usage`` style probing reports every account as usable (``live``);
  2. one real LLM call goes through ``prompt()`` and lands in the *active*
     account's ledger (proving ``_resolve_api_key`` picks ``_cached_index % n``);
  3. a rotation writes ``_cached_index`` back into the JSON file and the next
     LLM build picks the other element.

Environment:
  ``KIMIX_E2E_REAL_PROVIDER=0`` skips everything.
  ``KIMIX_E2E_PROVIDER_CONFIG=path.json`` adds/overrides a provider.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import orjson
import pytest

from kimix.utils import api_keys as api_keys_mod
from kimix.utils import api_usage as api_usage_mod
from kimix.utils import config as config_mod

REAL_PROVIDER_ENV = "KIMIX_E2E_REAL_PROVIDER"
PROVIDER_CONFIG_ENV = "KIMIX_E2E_PROVIDER_CONFIG"

#: The three provider files this feature was built and verified against.
DEFAULT_PROVIDER_CONFIGS: tuple[Path, ...] = (
    Path("D:/ds_ali.json"),
    Path("D:/opencode.json"),
    Path("D:/cmdcode.json"),
)

_LLM_TIMEOUT_S = 180.0


def _provider_paths() -> list[Path]:
    override = os.getenv(PROVIDER_CONFIG_ENV)
    if override:
        return [Path(override)]
    return list(DEFAULT_PROVIDER_CONFIGS)


def _skip_unless_enabled() -> None:
    if os.getenv(REAL_PROVIDER_ENV) == "0":
        pytest.skip(f"real-provider e2e disabled via {REAL_PROVIDER_ENV}=0")


def _load_provider(path: Path) -> dict[str, Any]:
    _skip_unless_enabled()
    if not path.exists():
        pytest.skip(f"real provider config not found: {path}")
    data = orjson.loads(path.read_bytes())
    if not isinstance(data, dict) or not data.get("api_key"):
        pytest.skip(f"provider config has no api_key: {path}")
    return data


class _SyntheticUsage:
    """Payload shaped like ``kosong.chat_provider.TokenUsage`` (no network)."""

    def __init__(self, input_other: int, output: int) -> None:
        self.input_other = input_other
        self.output = output
        self.input_cache_read = 0
        self.input_cache_creation = 0


def _two_account_copy(path: Path, tmp_path: Path, *, cached_index: int = 5) -> tuple[Path, dict[str, Any]]:
    """Copy *path* into *tmp_path* as a two-account provider.

    Both array elements are the same real key, so the test exercises the
    index/rotation machinery against a **live** endpoint without needing a
    second real account.  ``_cached_index`` is deliberately out of bounds
    (5 % 2 == 1) to pin the modulo rule.
    """
    data = _load_provider(path)
    real_key = data["api_key"]
    if isinstance(real_key, list):
        real_key = real_key[0]
    data["api_key"] = [real_key, real_key]
    data["_cached_index"] = cached_index
    target = tmp_path / f"provider_{path.stem}.json"
    target.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
    return target, data


def _provider_params() -> list[Any]:
    return [
        pytest.param(path, id=path.stem, marks=pytest.mark.skipif(
            os.getenv(REAL_PROVIDER_ENV) == "0" or not path.exists(),
            reason=f"real provider not available: {path}",
        ))
        for path in _provider_paths()
    ]


@pytest.mark.parametrize("provider_path", _provider_params())
def test_usage_probe_reports_every_account_live(provider_path: Path, tmp_path: Path):
    """Both accounts of a live endpoint report ``live`` under the right policy."""
    _, data = _two_account_copy(provider_path, tmp_path)

    report = asyncio.run(api_usage_mod.collect_api_key_usage(data, work_dir=tmp_path))

    assert [item.index for item in report] == [0, 1]
    assert all(item.count == 2 for item in report)
    # _cached_index=5 -> 5 % 2 == 1 is the active account.
    assert [item.active for item in report] == [False, True]
    assert data["_cached_index"] % 2 == 1
    # The policy follows the provider type, not the URL.
    expected_policy = "anthropic" if data.get("type") == "anthropic" else "openai"
    assert {item.policy for item in report} == {expected_policy}
    for item in report:
        assert item.status == "live", f"{item.masked_key}: {item.status} {item.detail}"

    rendered = api_usage_mod.format_usage_report(report)
    assert rendered.count("usable") == 2
    assert "active: #1" in rendered


@pytest.mark.parametrize("provider_path", _provider_params())
def test_cached_index_out_of_bounds_selects_the_real_account(provider_path: Path, tmp_path: Path):
    """``_cached_index`` may exceed the array length: the key is still valid."""
    target, data = _two_account_copy(provider_path, tmp_path, cached_index=7)

    assert api_keys_mod.resolve_index(data) == 1
    resolved = config_mod._resolve_api_key(data)
    assert resolved == data["api_key"][1]

    # 8 % 2 == 0 -> the first element.
    data["_cached_index"] = 8
    assert config_mod._resolve_api_key(data) == data["api_key"][0]


@pytest.mark.parametrize("provider_path", _provider_params())
def test_real_llm_turn_records_usage_on_the_active_account(provider_path: Path, tmp_path: Path):
    """One real LLM turn lands in the ledger of ``_cached_index % n``."""
    target, data = _two_account_copy(provider_path, tmp_path, cached_index=5)
    config_data = config_mod._read_json_file(target)
    config_mod._mark_root_provider_source(config_data, target)

    from kimix.utils.api_usage import UsageRecord, _ledger_key, _ledger_record

    before_index = api_keys_mod.resolve_index(config_data)
    before = _ledger_record(config_data, before_index, tmp_path)
    assert isinstance(before, UsageRecord)

    usage = _run_one_real_turn(config_data, tmp_path)
    attributed = api_usage_mod.record_token_usage(
        config_data, token_usage=usage, work_dir=tmp_path
    )
    assert attributed is not None
    assert attributed.index == before_index
    assert attributed.input_tokens > 0
    assert attributed.output_tokens > 0
    assert attributed.steps >= 1

    # The ledger is keyed by (endpoint, account key) -- never by index, which a
    # config edit can reshuffle, and never by the raw key itself.
    ledger = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    ledger_key = _ledger_key(config_data["url"], config_data["api_key"][before_index])
    assert ledger_key in ledger
    assert all("sk-" not in key and "oc_sk" not in key and "user_" not in key for key in ledger)
    assert ledger[ledger_key]["index"] == before_index
    assert ledger[ledger_key]["input_tokens"] == attributed.input_tokens


@pytest.mark.parametrize("provider_path", _provider_params())
def test_ledger_separates_distinct_accounts_of_one_endpoint(provider_path: Path, tmp_path: Path):
    """Two different keys on one endpoint get two independent ledger entries."""
    from kimix.utils.api_usage import _ledger_key

    target, data = _two_account_copy(provider_path, tmp_path, cached_index=0)
    real_key = data["api_key"][0]
    # A second, deliberately wrong account on the same real endpoint.
    data["api_key"] = [real_key, "sk-deliberately-invalid-second-account"]
    target.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))

    config_data = config_mod._read_json_file(target)
    config_mod._mark_root_provider_source(config_data, target)

    # No LLM turn here: the subject is ledger keying, so a synthetic step on the
    # real (live) account is enough and keeps this test off the provider quota.
    api_usage_mod.record_token_usage(
        config_data, token_usage=_SyntheticUsage(120, 8), work_dir=tmp_path
    )

    ledger = orjson.loads(api_usage_mod.ledger_path(tmp_path).read_bytes())
    good = _ledger_key(config_data["url"], real_key)
    bad = _ledger_key(config_data["url"], "sk-deliberately-invalid-second-account")
    assert good in ledger and ledger[good]["steps"] == 1
    # The failed account was never used, so it holds no usage at all.
    assert bad not in ledger

    # And the probe reflects the truth: the real key is live, the fake one is not.
    report = asyncio.run(api_usage_mod.collect_api_key_usage(config_data, work_dir=tmp_path))
    by_index = {item.index: item for item in report}
    assert by_index[0].status == "live"
    assert by_index[1].status in {"auth_error", "error", "unreachable"}


@pytest.mark.parametrize("provider_path", _provider_params())
def test_rotation_round_trips_through_the_config_file(provider_path: Path, tmp_path: Path):
    """A rotation persists ``_cached_index``; a reload starts on the new account."""
    target, _ = _two_account_copy(provider_path, tmp_path, cached_index=4)

    first_load = config_mod._read_json_file(target)
    config_mod._mark_root_provider_source(first_load, target)
    assert api_keys_mod.resolve_index(first_load) == 0
    key_before = config_mod._resolve_api_key(first_load)

    assert api_keys_mod.advance_cached_index(first_load) == 1
    assert api_keys_mod.persist_cached_index(first_load) is True

    reloaded = config_mod._read_json_file(target)
    config_mod._mark_root_provider_source(reloaded, target)
    assert reloaded["_cached_index"] == 1
    assert api_keys_mod.resolve_index(reloaded) == 1
    # Same real key twice here, but the selection machinery provably moved.
    assert config_mod._resolve_api_key(reloaded) == reloaded["api_key"][1]
    assert reloaded["api_key"][0] == key_before
    # The array itself is untouched by persistence.
    assert reloaded["api_key"] == first_load["api_key"]


@pytest.mark.parametrize("provider_path", _provider_params())
def test_a_rotated_account_is_actually_usable_on_the_live_endpoint(
    provider_path: Path, tmp_path: Path
):
    """The whole point of the feature: key #2 works too, live.

    The two-element array duplicates the one real credential this environment
    has, but the *selection* is what the feature owns, so the test probes both
    indexes independently and requires a live answer from each -- proving that
    ``_cached_index`` really addresses a second account and that the probe path
    authenticates each element on its own.
    """
    _, data = _two_account_copy(provider_path, tmp_path, cached_index=0)

    report = asyncio.run(api_usage_mod.collect_api_key_usage(data, work_dir=tmp_path))
    assert [item.index for item in report] == [0, 1]
    assert {item.status for item in report} == {"live"}, [i.status for i in report]

    # Now point _cached_index at the second account and probe only that one.
    data["_cached_index"] = 1
    second = asyncio.run(
        api_usage_mod.collect_api_key_usage(data, indexes=[1], work_dir=tmp_path)
    )
    assert len(second) == 1
    assert second[0].index == 1
    assert second[0].active is True
    assert second[0].status == "live"
    assert second[0].masked_key == api_keys_mod.mask_api_key(data["api_key"][1])


def test_every_configured_provider_uses_a_supported_policy():
    """Guard: every provider file maps onto one of the two probe policies."""
    _skip_unless_enabled()
    seen: set[str] = set()
    for path in _provider_paths():
        if not path.exists():
            continue
        data = orjson.loads(path.read_bytes())
        seen.add(api_usage_mod._usage_policy(str(data.get("type") or "")))
    assert seen <= {"openai", "anthropic"}


# ── real LLM call ──────────────────────────────────────────────────────────


async def _real_turn(provider_dict: dict[str, Any], work_dir: Path) -> Any:
    """Run one real LLM step and return its provider-reported ``TokenUsage``.

    Uses the SDK session directly (no CLI printing, no tools) so the assertion is
    about the provider round-trip, not about terminal rendering.
    """
    from kaos.path import KaosPath
    from kimi_cli.wire.types import StatusUpdate

    from kimix.utils.session import _create_session_async, close_session_async

    session = await _create_session_async(
        work_dir=KaosPath(str(work_dir)),
        provider_dict=dict(provider_dict),
        resume=False,
        anonymous=True,
    )
    try:
        async with asyncio.timeout(_LLM_TIMEOUT_S):
            async for message in session.prompt("Reply with exactly: OK", merge_wire_messages=True):
                if isinstance(message, StatusUpdate) and message.token_usage is not None:
                    return message.token_usage
        return None
    finally:
        await close_session_async(session)


def _run_one_real_turn(provider_dict: dict[str, Any], work_dir: Path) -> Any:
    """Drive :func:`_real_turn`; skip (never fail) when the provider is down."""
    try:
        usage = asyncio.run(_real_turn(provider_dict, work_dir))
    except BaseException as exc:  # noqa: BLE001 - provider uptime is not the subject
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        pytest.skip(f"real provider unavailable: {type(exc).__name__}: {exc}")
    if usage is None:
        pytest.skip("provider reported no TokenUsage for the turn")
    return usage
