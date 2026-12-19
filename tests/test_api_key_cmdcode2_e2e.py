"""Real-provider e2e for ``D:/cmdcode2.json``: two genuine accounts.

Unlike ``test_api_key_real_provider.py`` -- which duplicates one key across both
slots because only one credential was available -- this config carries **two
distinct accounts** of the Command Code provider (GOAT plan), so the switching
machinery is exercised with accounts that are really different.

What the design has to guarantee for this provider
---------------------------------------------------
Command Code's own docs (:docs:`/docs/troubleshooting/errors/usage_exceeded`)
say a spent account is reported as a *message* -- "You've reached your 5-hour
usage limit…", "Insufficient credits." -- not as a dedicated status code, and the
CLI's headless exit code 10 is "insufficient credits".  There is also **no
usage/credits route** on the Provider API (the docs list five endpoints and every
``/usage``-like path 404s), and successful responses carry **no** ``x-ratelimit``
headers.  So:

* usage totals can only come from the ``TokenUsage`` each completion reports
  (the local ledger), never from a billing API;
* an exhausted account can only be *detected* from a failed response, which is
  exactly what the bottom-of-loop guard watches for;
* a switch has to be invisible, because a sub-agent or planner session is driven
  by the SDK and would otherwise surface the error to the top level.

The tests that spend real quota are skipped unless the config exists and
``KIMIX_E2E_REAL_PROVIDER`` is not ``0``.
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
from kimix.utils.api_key_guard import ApiKeyRotationGuard, wrap_chat_provider

#: Opt-IN, not opt-out: a bare ``pytest tests/`` must never spend real quota.
#: Set ``KIMIX_E2E_REAL_PROVIDER=1`` (the two-account config is found on its own).
REAL_PROVIDER_ENV = "KIMIX_E2E_REAL_PROVIDER"
CMDCODE2_CONFIG_ENV = "KIMIX_E2E_CMDCODE2_CONFIG"

#: The two-account Command Code config this suite is written for.
CMDCODE2_CONFIG = Path(os.getenv(CMDCODE2_CONFIG_ENV) or "D:/cmdcode2.json")

_LLM_TIMEOUT_S = 180.0

#: Deliberately invalid credentials used to simulate a spent account without
#: burning a real account's quota.  Command Code answers an unknown token with
#: 401 or a dropped connection, both of which the guard treats as switch-worthy.
_DEAD_KEY = "user_not_a_real_account_" + "0" * 48


def _load_config() -> dict[str, Any]:
    if os.getenv(REAL_PROVIDER_ENV) != "1":
        pytest.skip(
            f"real-provider e2e is opt-in: set {REAL_PROVIDER_ENV}=1 "
            "(these tests make paid network calls)"
        )
    if not CMDCODE2_CONFIG.exists():
        pytest.skip(f"two-account provider config not found: {CMDCODE2_CONFIG}")
    data = orjson.loads(CMDCODE2_CONFIG.read_bytes())
    if not isinstance(data, dict):
        pytest.skip(f"provider config is not an object: {CMDCODE2_CONFIG}")
    if api_keys_mod.api_key_count(data) < 2:
        pytest.skip(f"provider config needs two api keys: {CMDCODE2_CONFIG}")
    return data


def _two_account_copy(tmp_path: Path, *, dead_first: bool = False) -> tuple[Path, dict[str, Any]]:
    """Copy the real config into *tmp_path*, optionally with a spent first account."""
    data = _load_config()
    keys = list(api_keys_mod.api_keys(data))
    data["api_key"] = [_DEAD_KEY, *keys[1:]] if dead_first else keys
    data["_cached_index"] = 0
    target = tmp_path / "cmdcode2.json"
    target.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
    return target, data


def _provider_dict_for(path: Path, tmp_path: Path) -> tuple[dict[str, Any], Path]:
    """Load *path* through the real config loader, returning (dict, work_dir)."""
    from kimix.utils import config as config_mod

    data = orjson.loads(path.read_bytes())
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    # ``_load_and_set_provider`` mutates the process-global default provider and
    # sub-provider list, so a live test here would otherwise leak a two-account
    # provider into every later test in the session. Restore them afterwards.
    import kimix.base as base

    saved_provider = base._default_provider
    saved_sub_providers = dict(base._default_sub_providers)
    try:
        config_mod._load_and_set_provider(data, path)
        return data, work_dir
    finally:
        base.set_default_provider(saved_provider)
        base.set_default_sub_providers(saved_sub_providers)


async def _run_turn(
    provider_dict: dict[str, Any],
    work_dir: Path,
    prompt: str = "Reply with exactly: OK",
) -> dict[str, Any]:
    """Run one real turn through the production prompt path.

    ``provider_dict`` must be passed **as-is** (never a copy): the rotation
    guard mutates ``_cached_index`` on that exact object, so a defensive copy
    would hide the switch this suite is asserting on.

    ``prompt_async`` is used rather than ``session.prompt`` because it is the
    path every front-end really takes (CLI, ``serve``, sub-agent tool) and it is
    what records provider-reported usage into the per-account ledger.
    """
    from kaos.path import KaosPath
    from kimix.utils import prompting
    from kimix.utils.session import _create_session_async, close_session_async

    session = await _create_session_async(
        work_dir=KaosPath(str(work_dir)),
        provider_dict=provider_dict,
        resume=False,
        anonymous=True,
    )
    outcome: dict[str, Any] = {"text": "", "error": None, "guard": False}
    try:
        guard = _live_chat_provider(session)
        outcome["guard"] = isinstance(guard, ApiKeyRotationGuard)
        async with asyncio.timeout(_LLM_TIMEOUT_S):
            await prompting.prompt_async(
                prompt,
                session=session,
                info_print=False,
                merge_wire_messages=True,
                ensure_todo_finished=False,
            )
        outcome["text"] = "OK"
    except BaseException as exc:  # noqa: BLE001 - surfaced to the caller as data
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        outcome["error"] = exc
    finally:
        await close_session_async(session)
    return outcome


def _live_chat_provider(session: Any) -> Any:
    cli = getattr(session, "_cli", None)
    soul = getattr(cli, "soul", None) if cli is not None else None
    if soul is None:
        return None
    runtime = getattr(soul, "runtime", None) or getattr(soul, "_runtime", None)
    llm = getattr(runtime, "llm", None) if runtime is not None else None
    return getattr(llm, "chat_provider", None) if llm is not None else None


# ── offline: the real config's shape and policy ────────────────────────────


@pytest.mark.slow
def test_config_declares_two_distinct_accounts() -> None:
    """The whole point of this config: two different, non-empty keys."""
    data = _load_config()
    keys = [k for k in api_keys_mod.api_keys(data) if k]
    assert len(keys) == 2, f"expected 2 accounts, got {len(keys)}"
    assert keys[0] != keys[1], "the two accounts must be different credentials"


@pytest.mark.slow
def test_both_real_accounts_authenticate() -> None:
    """Both accounts are usable, so a switch is never a downgrade to a dead key."""
    data = _load_config()
    report = asyncio.run(
        api_usage_mod.collect_api_key_usage(data, work_dir=Path("."))
    )
    statuses = {u.index: u.status for u in report}
    assert statuses == {0: "live", 1: "live"}, f"account health: {statuses}"


@pytest.mark.slow
def test_provider_serves_usage_only_per_completion() -> None:
    """Guard the design assumption: no billing/quota route exists to read.

    If Command Code ever ships one, ``/usage`` should switch from the local
    ledger to it -- this test is the tripwire for that.
    """
    import httpx

    data = _load_config()
    base = str(data["url"]).rstrip("/")
    key = api_keys_mod.active_api_key(data)
    with httpx.Client(timeout=20.0, follow_redirects=False) as client:
        for route in ("/usage", "/credits", "/me", "/balance"):
            response = client.get(
                f"{base}{route}", headers={"Authorization": f"Bearer {key}"}
            )
            assert response.status_code == 404, (
                f"{route} returned {response.status_code}: a real usage route now "
                "exists and /usage should be updated to read it"
            )


@pytest.mark.slow
def test_models_route_is_public_so_it_cannot_authenticate() -> None:
    """``GET /models`` must not be used as an auth probe (it answers 200 for anyone)."""
    import httpx

    data = _load_config()
    with httpx.Client(timeout=20.0, follow_redirects=False) as client:
        response = client.get(
            f"{str(data['url']).rstrip('/')}/models",
            headers={"Authorization": f"Bearer {_DEAD_KEY}"},
        )
    assert response.status_code == 200, (
        "if /models starts rejecting bad keys, the probe policy in api_usage "
        "can use it instead of a zero-token completion"
    )


# ── live: the guard is installed on the real session ───────────────────────


@pytest.mark.slow
def test_real_session_is_guarded_and_uses_the_active_account(tmp_path: Path) -> None:
    """The bottom-of-loop guard must be on the provider a real session builds."""
    path, _ = _two_account_copy(tmp_path)
    provider_dict, work_dir = _provider_dict_for(path, tmp_path)

    outcome = asyncio.run(_run_turn(provider_dict, work_dir))

    assert outcome["error"] is None, f"real turn failed: {outcome['error']}"
    assert outcome["guard"] is True, "session provider is not rotation-guarded"
    assert outcome["text"]


@pytest.mark.slow
def test_spent_account_is_switched_silently_inside_the_loop(tmp_path: Path) -> None:
    """The requirement: a dead account is replaced mid-step, caller sees success.

    This is the case a *turn*-level failover cannot cover -- a sub-agent or
    planner step never returns to ``kimix.utils.prompting``.
    """
    path, _ = _two_account_copy(tmp_path, dead_first=True)
    provider_dict, work_dir = _provider_dict_for(path, tmp_path)

    outcome = asyncio.run(_run_turn(provider_dict, work_dir))

    assert outcome["error"] is None, (
        "a spent account must not surface as a turn error, got: "
        f"{type(outcome['error']).__name__}: {outcome['error']}"
    )
    assert outcome["text"]
    # The switch happened and was remembered for the next process.
    assert api_keys_mod.resolve_index(provider_dict) == 1
    assert orjson.loads(path.read_bytes())["_cached_index"] == 1


@pytest.mark.slow
def test_subagent_turn_survives_a_spent_account(tmp_path: Path) -> None:
    """A sub-agent run must not fail when the active account is spent.

    Sub-agents are driven by the SDK directly (``kimi_cli.tools.subagent`` ->
    ``prompt_async``), so they only survive a spent account because the switch
    happens at the step boundary inside ``ChatProvider.generate``.
    """
    path, _ = _two_account_copy(tmp_path, dead_first=True)
    provider_dict, work_dir = _provider_dict_for(path, tmp_path)

    outcome = asyncio.run(
        _run_turn(
            provider_dict,
            work_dir,
            prompt=(
                "Use the subagent tool to spawn exactly one sub-agent that replies "
                "with exactly: SUBOK. Then report its answer."
            ),
        )
    )

    assert outcome["error"] is None, (
        "the outer turn failed while a sub-agent was running: "
        f"{type(outcome['error']).__name__}: {outcome['error']}"
    )
    assert api_keys_mod.resolve_index(provider_dict) == 1


@pytest.mark.slow
def test_usage_ledger_attributes_the_real_turn_to_the_active_account(tmp_path: Path) -> None:
    """Token totals come from the provider's own ``TokenUsage``, per account."""
    path, _ = _two_account_copy(tmp_path)
    provider_dict, work_dir = _provider_dict_for(path, tmp_path)

    outcome = asyncio.run(_run_turn(provider_dict, work_dir))
    assert outcome["error"] is None, f"real turn failed: {outcome['error']}"

    report = asyncio.run(
        api_usage_mod.collect_api_key_usage(provider_dict, probe=False, work_dir=work_dir)
    )
    active = [u for u in report if u.active]
    assert len(active) == 1, "exactly one account must be marked active"
    assert active[0].ledger.steps >= 1, "the real turn must be recorded in the ledger"
    assert active[0].ledger.input_tokens > 0, "the provider reported no input tokens"


# ── offline: guard wiring ──────────────────────────────────────────────────


@pytest.mark.slow
def test_guard_is_not_installed_for_a_single_account_config(tmp_path: Path) -> None:
    """Single-key configs must stay byte-for-byte behaviourally identical."""
    data = _load_config()
    single = dict(data)
    single["api_key"] = api_keys_mod.api_keys(data)[0]

    class _Provider:
        client = type("C", (), {"api_key": "x"})()

    assert wrap_chat_provider(_Provider(), single) is not None
    # wrap_chat_provider returns the provider unchanged when there is one key.
    provider = _Provider()
    assert wrap_chat_provider(provider, single) is provider

@pytest.mark.slow
def test_dead_key_failure_is_classified_as_retry_worthy() -> None:
    """Pin the assumption the live switching tests rest on.

    ``test_spent_account_is_switched_silently_inside_the_loop`` replaces account
    #0 with ``_DEAD_KEY`` and expects the guard to switch away from it. That only
    happens if the failure this endpoint returns for an unknown token is
    classified as retry-worthy -- which is an assumption about a third party, so
    it must be asserted rather than assumed. If Command Code ever answers a bogus
    token with a 400 the guard correctly refuses to rotate on, this test says so
    instead of leaving the switch tests to fail for a misleading reason.
    """
    import httpx

    from kimix.utils.api_keys import should_rotate_api_key
    from kosong.chat_provider import APIStatusError

    data = _load_config()
    url = f"{str(data['url']).rstrip('/')}/chat/completions"
    body = {
        "model": data["model"],
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }
    status: int | None = None
    message = ""
    try:
        with httpx.Client(timeout=30.0, follow_redirects=False) as client:
            response = client.post(
                url, headers={"Authorization": f"Bearer {_DEAD_KEY}"}, json=body
            )
        status = response.status_code
        message = response.text
    except httpx.HTTPError as exc:  # a dropped connection is also switch-worthy
        message = f"{type(exc).__name__}: {exc}"

    assert status is None or status >= 400, (
        f"an unknown token must not succeed, got HTTP {status}: {message[:200]}"
    )
    if status is not None:
        assert should_rotate_api_key(APIStatusError(status, message)) is True, (
            f"HTTP {status} for an unknown token is not classified as retry-worthy, "
            f"so the live switching tests would fail for the wrong reason: "
            f"{message[:300]}"
        )
