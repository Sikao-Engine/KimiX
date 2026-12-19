"""Unit tests for bottom-of-loop api key rotation (``api_key_guard``).

These are the *real* requirement behind multi-account support: when one account
runs out of plan usage **in the middle of a session**, the switch must happen at
the bottom of the agent loop and be invisible to the caller -- because a
sub-agent, planner or supervisor turn is driven by the SDK directly and never
sees ``kimix.utils.prompting``'s turn-level failover.

The guard wraps ``ChatProvider.generate``, the single call every agent type
funnels through, and swaps ``client.api_key`` in place so no session restart is
needed. Everything here is mocked: the live accounts are covered by
``test_api_key_cmdcode2_e2e.py``.
"""

from __future__ import annotations

import asyncio
import copy
from typing import Any

import pytest

from kimix.utils.api_key_guard import ApiKeyRotationGuard, wrap_chat_provider
from kimix.utils.api_keys import (
    install_api_key_on_provider,
    provider_api_key,
    resolve_index,
    should_rotate_api_key,
)
from kosong.chat_provider import APIConnectionError, APIStatusError, ChatProviderError



# ── fakes ──────────────────────────────────────────────────────────────────


class _FakeClient:
    """Stand-in for ``AsyncOpenAI`` / ``AsyncAnthropic`` (only ``api_key``)."""

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key


class _FakeStream:
    """Async iterable shaped like ``kosong``'s ``StreamedMessage``."""

    def __init__(self, *parts: Any, error: BaseException | None = None) -> None:
        self._parts = list(parts)
        self._error = error

    def __aiter__(self) -> Any:
        async def _iterate() -> Any:
            for part in self._parts:
                yield part
            if self._error is not None:
                raise self._error

        return _iterate()


class _FakeProvider:
    """Minimal ``ChatProvider`` with the SDK's copy-based kwargs API.

    Models the real lazy-client design deliberately: the SDK client is built
    from ``_api_key`` only when first touched, and ``copy.copy`` yields a clone
    whose ``_client_instance`` is still ``None``. That mechanism is what made
    a ``client.api_key``-only swap revert on the next step, so the fake must
    reproduce it for the regression tests to mean anything.
    """

    name = "fake"

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._client_instance: _FakeClient | None = None
        self._generation_kwargs: dict[str, Any] = {}

    @property
    def client(self) -> _FakeClient:
        if self._client_instance is None:
            # Mirrors OpenAICompatibleProviderMixin.client: built from _api_key.
            self._client_instance = _FakeClient(self._api_key)
        return self._client_instance

    @client.setter
    def client(self, value: _FakeClient) -> None:
        self._client_instance = value

    async def generate(self, system_prompt: str, tools: Any, history: Any) -> _FakeStream:
        return _FakeStream(f"OK:{self.client.api_key}")

    def with_thinking(self, effort: Any) -> "_FakeProvider":
        return copy.copy(self)

    def with_generation_kwargs(self, **kwargs: Any) -> "_FakeProvider":
        clone = copy.copy(self)
        clone._generation_kwargs = dict(self._generation_kwargs)
        clone._generation_kwargs.update(kwargs)
        return clone


class _ExhaustingProvider(_FakeProvider):
    """Fails while the live key is in *dead_keys*, succeeds otherwise."""

    def __init__(self, api_key: str, dead_keys: set[str]) -> None:
        super().__init__(api_key)
        self.dead_keys = dead_keys
        self.calls = 0
        self.error: BaseException = APIStatusError(
            429, "You've reached your 5-hour usage limit. Resets in 2h 41m."
        )

    async def generate(self, system_prompt: str, tools: Any, history: Any) -> _FakeStream:
        self.calls += 1
        if self.client.api_key in self.dead_keys:
            raise self.error
        return _FakeStream(f"OK:{self.client.api_key}")


async def _drain(stream: Any) -> str:
    """Collect every part of a streamed response into one string."""
    return "".join([part async for part in stream])


def _provider_dict(*keys: str, index: int = 0) -> dict[str, Any]:
    return {"api_key": list(keys), "_cached_index": index, "url": "https://example.test/v1"}


# ── exhaustion classification (what makes a switch worth attempting) ────────


@pytest.mark.parametrize(
    "status,message",
    [
        # Command Code's documented answer for a spent account. There is no
        # dedicated status: the docs describe the message, and the CLI's own
        # exit code 10 is "insufficient credits".
        (429, "You've reached your 5-hour usage limit. Resets in 2h 41m (3:00 PM)."),
        (403, "You've reached your weekly usage limit."),
        (400, "You've reached the $10.00/mo spending limit your organization set for GLM-5."),
        (400, "Insufficient credits."),
        (429, "Insufficient credits."),
        (402, "Insufficient credits."),
        (429, "rate_limit_error: Rate-limited by the upstream."),
        (503, "overloaded_error"),
    ],
)
def test_exhausted_account_is_retry_worthy(status: int, message: str) -> None:
    """Every documented way of saying "this account is spent" must rotate."""
    assert should_rotate_api_key(APIStatusError(status, message)) is True


@pytest.mark.parametrize(
    "status,message",
    [
        (400, "invalid_request_error: messages must be non-empty"),
        (400, "session_id_required"),  # Command Code, from 2026-12-23
        (404, "not found"),
        (422, "cmd_zdr_no_providers"),
        (400, "unsupported_model"),
    ],
)
def test_deterministic_error_is_not_retry_worthy(status: int, message: str) -> None:
    """A broken request fails identically on every account: never rotate."""
    assert should_rotate_api_key(APIStatusError(status, message)) is False


# ── the guard rotates inside generate() ────────────────────────────────────


@pytest.mark.asyncio
async def test_generate_switches_account_silently() -> None:
    """A spent account is replaced mid-step; the caller sees only success."""
    provider_dict = _provider_dict("keyA", "keyB")
    provider = _ExhaustingProvider("keyA", dead_keys={"keyA"})
    guard = wrap_chat_provider(provider, provider_dict)

    result = await _drain(await guard.generate("system", [], []))

    assert result == "OK:keyB"  # the caller never learns a switch happened
    assert provider.calls == 2  # one failure, one retry -- not a cascade
    assert resolve_index(provider_dict) == 1


@pytest.mark.asyncio
async def test_generate_walks_past_several_dead_accounts() -> None:
    provider_dict = _provider_dict("keyA", "keyB", "keyC")
    provider = _ExhaustingProvider("keyA", dead_keys={"keyA", "keyB"})
    guard = wrap_chat_provider(provider, provider_dict)

    assert await _drain(await guard.generate("s", [], [])) == "OK:keyC"
    assert resolve_index(provider_dict) == 2


@pytest.mark.asyncio
async def test_generate_does_not_retry_a_deterministic_error() -> None:
    """A 400 that no account can fix must keep propagating unchanged."""
    provider_dict = _provider_dict("keyA", "keyB")
    provider = _ExhaustingProvider("keyA", dead_keys={"keyA"})
    provider.error = APIStatusError(400, "invalid_request_error: bad body")
    guard = wrap_chat_provider(provider, provider_dict)

    with pytest.raises(APIStatusError) as caught:
        await guard.generate("s", [], [])

    assert caught.value.status_code == 400
    assert provider.calls == 1  # no rotation attempted
    assert resolve_index(provider_dict) == 0


@pytest.mark.asyncio
async def test_generate_reraises_when_every_account_is_dead() -> None:
    """Exhausting the whole list must surface the original error, not hang."""
    provider_dict = _provider_dict("keyA", "keyB")
    provider = _ExhaustingProvider("keyA", dead_keys={"keyA", "keyB"})
    guard = wrap_chat_provider(provider, provider_dict)

    with pytest.raises(APIStatusError) as caught:
        await guard.generate("s", [], [])

    assert caught.value.status_code == 429
    assert provider.calls == 2  # each account tried exactly once


@pytest.mark.asyncio
async def test_generate_rotates_on_connection_failure() -> None:
    """A dropped connection is account-agnostic enough to justify a switch."""
    provider_dict = _provider_dict("keyA", "keyB")

    class _Dropping(_FakeProvider):
        calls = 0

        async def generate(self, system_prompt: str, tools: Any, history: Any) -> _FakeStream:
            type(self).calls += 1
            if self.client.api_key == "keyA":
                raise APIConnectionError("connection reset")
            return _FakeStream(f"OK:{self.client.api_key}")

    guard = wrap_chat_provider(_Dropping("keyA"), provider_dict)
    assert await _drain(await guard.generate("s", [], [])) == "OK:keyB"


@pytest.mark.asyncio
async def test_single_key_provider_is_not_wrapped() -> None:
    """Single-account configs must behave exactly as before this feature."""
    provider = _FakeProvider("only")
    assert wrap_chat_provider(provider, _provider_dict("only")) is provider
    assert wrap_chat_provider(provider, {}) is provider
    assert wrap_chat_provider(provider, None) is provider


# ── passthrough: the guard must be a drop-in ChatProvider ──────────────────


def test_guard_proxies_attributes_to_the_inner_provider() -> None:
    inner = _FakeProvider("keyA")
    inner.custom_marker = "x"  # type: ignore[attr-defined]
    guard = wrap_chat_provider(inner, _provider_dict("keyA", "keyB"))

    assert guard.model_name if hasattr(inner, "model_name") else True
    assert guard.custom_marker == "x"


def test_guard_survives_the_sdk_copy_path() -> None:
    """``with_generation_kwargs`` shallow-copies; the copy must stay guarded.

    ``apply_generation_kwargs`` returns ``copy.copy(self)``. An unwrapped copy
    would lose rotation for every subsequent step, so both provider-copying
    methods must return a guard.
    """
    inner = _FakeProvider("keyA")
    guard = wrap_chat_provider(inner, _provider_dict("keyA", "keyB"))

    for clone in (guard.with_generation_kwargs(max_tokens=7), guard.with_thinking("high")):
        assert isinstance(clone, ApiKeyRotationGuard)
        assert clone.provider_dict is guard.provider_dict


@pytest.mark.asyncio
async def test_cloned_guard_still_rotates() -> None:
    provider_dict = _provider_dict("keyA", "keyB")
    provider = _ExhaustingProvider("keyA", dead_keys={"keyA"})
    clone = wrap_chat_provider(provider, provider_dict).with_generation_kwargs(max_tokens=9)

    assert await _drain(await clone.generate("s", [], [])) == "OK:keyB"


def test_guard_does_not_replace_a_single_key_provider_with_itself() -> None:
    inner = _FakeProvider("keyA")
    provider_dict = _provider_dict("keyA", "keyB")
    guard = wrap_chat_provider(inner, provider_dict)

    assert wrap_chat_provider(guard, provider_dict) is guard


# ── in-place key installation ──────────────────────────────────────────────


def test_install_api_key_rewrites_the_live_client() -> None:
    provider = _FakeProvider("old")
    assert install_api_key_on_provider(provider, "new") is True
    assert provider.client.api_key == "new"
    assert provider_api_key(provider) == "new"


def test_install_api_key_reports_failure_for_a_keyless_provider() -> None:
    class _NoClient:
        pass

    assert install_api_key_on_provider(_NoClient(), "new") is False


def test_install_api_key_never_raises_when_the_setter_is_read_only() -> None:
    class _Frozen:
        @property
        def api_key(self) -> str:
            return "fixed"

    class _ProviderWithFrozenClient:
        client = _Frozen()

    assert install_api_key_on_provider(_ProviderWithFrozenClient(), "new") is False


# ── the switch is persisted for the next process ───────────────────────────


@pytest.mark.asyncio
async def test_rotation_persists_the_new_index(tmp_path, monkeypatch) -> None:
    """A switch must survive the process, or the next run starts spent."""
    import orjson

    config_path = tmp_path / "provider.json"
    config_path.write_bytes(
        orjson.dumps({"api_key": ["keyA", "keyB"], "_cached_index": 0})
    )
    provider_dict = {
        "api_key": ["keyA", "keyB"],
        "_cached_index": 0,
        "_source_path": str(config_path),
        "_source_root": True,
    }
    guard = wrap_chat_provider(_ExhaustingProvider("keyA", dead_keys={"keyA"}), provider_dict)

    await guard.generate("s", [], [])

    assert orjson.loads(config_path.read_bytes())["_cached_index"] == 1


@pytest.mark.asyncio
async def test_rotation_survives_an_unwritable_config_file(tmp_path) -> None:
    """A read-only config costs us the write, never the in-memory switch."""
    provider_dict = _provider_dict("keyA", "keyB")
    provider_dict["_source_path"] = str(tmp_path / "missing-dir" / "nope.json")
    guard = wrap_chat_provider(_ExhaustingProvider("keyA", dead_keys={"keyA"}), provider_dict)

    assert await _drain(await guard.generate("s", [], [])) == "OK:keyB"
    assert resolve_index(provider_dict) == 1

# ── regressions from the code review (each fails without its fix) ───────────
#
# The five tests below drive the guard the way ``KimiSoul`` does -- on a fresh
# ``copy.copy`` clone per step -- which is what the first version of this file
# failed to do, and why the defects it now pins were missed.


class _LazyClientProvider(_FakeProvider):
    """Fake provider that satisfies the whole ``ChatProvider`` protocol.

    Real providers expose ``name`` / ``model_name`` / ``thinking_effort``, so the
    ``isinstance`` regression test is only meaningful when the fake does too.
    """

    model_name = "fake-model"

    @property
    def thinking_effort(self) -> str | None:
        return None

    def on_retryable_error(self, error: BaseException) -> bool:
        return True


def _clone(guard: ApiKeyRotationGuard, max_tokens: int) -> ApiKeyRotationGuard:
    """Reproduce KimiSoul's per-step clone (``with_output_budget_cap``)."""
    return guard.with_generation_kwargs(max_tokens=max_tokens)


@pytest.mark.asyncio
async def test_rotation_is_sticky_across_consecutive_steps() -> None:
    """BLOCKER: the switch must survive the per-step ``copy.copy`` clone.

    ``KimiSoul`` never calls ``generate`` on the provider it was given: it calls
    it on a per-step clone whose ``_client_instance`` is still ``None``, so the
    clone rebuilds its client from ``_api_key``. Rewriting only
    ``client.api_key`` therefore made every *other* step fall back to the spent
    account and alternate forever.
    """
    provider_dict = _provider_dict("SPENT", "GOOD")
    guard = wrap_chat_provider(_ExhaustingProvider("SPENT", dead_keys={"SPENT"}), provider_dict)

    seen = []
    for step in range(4):
        stream = await _clone(guard, 1000 + step).generate("s", [], [])
        seen.append(await _drain(stream))

    assert seen == ["OK:GOOD"] * 4, f"account alternated between steps: {seen}"
    assert resolve_index(provider_dict) == 1


@pytest.mark.asyncio
async def test_two_sessions_sharing_one_dict_both_reach_the_good_account() -> None:
    """BLOCKER: ``_cached_index`` is shared, the client is not.

    A sub-agent and its parent hold the same provider dict but different
    clients. After the sub-agent rotates, the parent still holds the spent key;
    deriving "current" from the shared dict made the parent try the spent key
    twice and never reach the good account.
    """
    provider_dict = _provider_dict("SPENT", "GOOD")
    sub = wrap_chat_provider(_ExhaustingProvider("SPENT", dead_keys={"SPENT"}), provider_dict)
    main = wrap_chat_provider(_ExhaustingProvider("SPENT", dead_keys={"SPENT"}), provider_dict)

    assert await _drain(await sub.generate("s", [], [])) == "OK:GOOD"
    assert await _drain(await main.generate("s", [], [])) == "OK:GOOD"


@pytest.mark.asyncio
async def test_mid_stream_quota_error_rotates_before_any_output() -> None:
    """BLOCKER: a spent account often surfaces *while iterating* the stream.

    ``kosong/_generate.py`` awaits ``generate`` inside the guard's try, but
    iterates the returned stream outside it -- and the SDK converts an in-stream
    SSE ``{"error": …}`` payload into a ``ChatProviderError`` at that point. A
    status-less error must still be classified and rotated, or the switch
    silently never happens for the most common Command Code failure.
    """
    provider_dict = _provider_dict("SPENT", "GOOD")

    class _MidStream(_FakeProvider):
        async def generate(self, system_prompt: str, tools: Any, history: Any) -> Any:
            key = self.client.api_key
            if key == "SPENT":
                return _FakeStream(
                    error=ChatProviderError(
                        "Error: You've reached your 5-hour usage limit. Resets in 2h 41m."
                    )
                )
            return _FakeStream(f"OK:{key}")

    guard = wrap_chat_provider(_MidStream("SPENT"), provider_dict)
    assert await _drain(await guard.generate("s", [], [])) == "OK:GOOD"
    assert resolve_index(provider_dict) == 1


@pytest.mark.asyncio
async def test_mid_stream_error_after_output_is_not_retried() -> None:
    """A retry after parts were delivered would duplicate content: propagate."""
    provider_dict = _provider_dict("SPENT", "GOOD")

    class _Partial(_FakeProvider):
        async def generate(self, system_prompt: str, tools: Any, history: Any) -> Any:
            return _FakeStream(
                "partial",
                error=ChatProviderError("Error: You've reached your 5-hour usage limit."),
            )

    guard = wrap_chat_provider(_Partial("SPENT"), provider_dict)
    collected = []
    with pytest.raises(ChatProviderError):
        async for part in await guard.generate("s", [], []):
            collected.append(part)

    assert collected == ["partial"]
    assert resolve_index(provider_dict) == 0, "must not rotate after emitting"


@pytest.mark.asyncio
async def test_cancellation_does_not_rotate() -> None:
    """MAJOR: ``CancelledError`` is control flow, not a spent account.

    Rotating on it would burn every account and persist a key that was never
    proven to work -- one Ctrl-C issuing one request per account.

    Two defences are needed and both are pinned here: ``except Exception`` already
    skips ``CancelledError`` (it derives from ``BaseException``), but
    ``should_rotate_api_key`` walks the ``__context__`` chain, so a cancellation
    raised *while handling* a connection error is classified as rotate-worthy.
    The guard must therefore re-raise the control-flow exceptions explicitly.
    """
    provider_dict = _provider_dict("k0", "k1", "k2")

    class _Cancelling(_FakeProvider):
        calls = 0

        async def generate(self, system_prompt: str, tools: Any, history: Any) -> Any:
            type(self).calls += 1
            # A cancellation very often arrives *while handling* a transport
            # error, which links it to a rotate-worthy exception through
            # ``__context__``. ``should_rotate_api_key`` walks that chain, so a
            # naive ``except BaseException`` would classify this as a spent
            # account and try every key on one Ctrl-C.
            try:
                try:
                    raise APIConnectionError("connection reset")
                except APIConnectionError:
                    raise asyncio.CancelledError() from None
            except asyncio.CancelledError:
                raise

    guard = wrap_chat_provider(_Cancelling("k0"), provider_dict)
    with pytest.raises(asyncio.CancelledError):
        await guard.generate("s", [], [])

    assert _Cancelling.calls == 1, "one cancel must not try every account"
    assert resolve_index(provider_dict) == 0


def test_guard_is_instance_of_the_wrapped_protocols() -> None:
    """MAJOR: ``runtime_checkable`` protocols ignore ``__getattr__``.

    Without ``__class__`` delegation ``isinstance(guard, RetryableChatProvider)``
    is False, which silently disabled connection recovery
    (``kimisoul`` gates ``on_retryable_error`` on that check) for exactly the
    multi-account configs. ``kimi_cli.auth.oauth`` also asserts
    ``isinstance(..., Kimi)``.
    """
    from kosong.chat_provider import ChatProvider, RetryableChatProvider

    guard = wrap_chat_provider(_LazyClientProvider("k0"), _provider_dict("k0", "k1"))

    assert isinstance(guard, ChatProvider)
    assert isinstance(guard, RetryableChatProvider)
    assert isinstance(guard.inner, ChatProvider)
    # The guard must still *be* the guard for its own isinstance check.
    assert type(guard) is ApiKeyRotationGuard


def test_every_with_method_keeps_the_guard() -> None:
    """MAJOR: an unwrapped ``with_*`` copy silently loses rotation."""
    inner = _LazyClientProvider("k0")
    inner.with_extra_body = lambda **kw: copy.copy(inner)  # type: ignore[attr-defined]
    inner.with_parallel_tool_calls = lambda **kw: copy.copy(inner)  # type: ignore[attr-defined]
    guard = wrap_chat_provider(inner, _provider_dict("k0", "k1"))

    for name in ("with_thinking", "with_generation_kwargs", "with_extra_body", "with_parallel_tool_calls"):
        clone = getattr(guard, name)("high") if name == "with_thinking" else getattr(guard, name)()
        assert isinstance(clone, ApiKeyRotationGuard), f"{name} dropped the guard"


def test_status_less_quota_error_is_retry_worthy() -> None:
    """BLOCKER: an in-stream error has no status code, so classify by message."""
    for message in (
        "Error: You've reached your 5-hour usage limit. Resets in 2h 41m.",
        "Error: Insufficient credits.",
        "Error: rate limit exceeded",
    ):
        assert should_rotate_api_key(ChatProviderError(message)) is True, message
    # A genuinely malformed stream must not rotate.
    assert should_rotate_api_key(ChatProviderError("Error: malformed JSON chunk")) is False


def test_install_syncs_the_constructor_field_used_by_future_clients() -> None:
    """BLOCKER root cause: a lazily-built client reads ``_api_key``."""
    provider = _FakeProvider("old")
    assert install_api_key_on_provider(provider, "new") is True
    assert provider._api_key == "new", "future clients would rebuild on the old key"
    assert provider.client.api_key == "new"
    # A fresh clone (as ``copy.copy`` makes) must build on the new key.
    assert copy.copy(provider).client.api_key == "new"


def test_provider_without_a_reachable_key_is_not_wrapped() -> None:
    """MINOR: wrapping a provider whose key cannot be swapped only costs it the
    ``RetryableChatProvider`` fast path without ever rotating."""

    class _Keyless:
        client = None

    provider = _Keyless()
    assert wrap_chat_provider(provider, _provider_dict("a", "b")) is provider


@pytest.mark.asyncio
async def test_a_sibling_sessions_rotation_is_adopted_without_a_wasted_request() -> None:
    """The shared dict already names the good account: use it, don't re-probe.

    A sub-agent and its parent share the provider dict but not the client. When
    the sub-agent has already rotated to index 1, the parent's client is still on
    the spent key. Re-asserting the shared index before the first attempt costs
    one request instead of one failed request plus one retry -- and, more
    importantly, keeps "the account this client uses" and "_cached_index" from
    disagreeing, which is what made the guard alternate between accounts.
    """
    provider_dict = _provider_dict("SPENT", "GOOD", index=1)  # sibling already switched
    provider = _ExhaustingProvider("SPENT", dead_keys={"SPENT"})
    guard = wrap_chat_provider(provider, provider_dict)

    assert await _drain(await guard.generate("s", [], [])) == "OK:GOOD"
    assert provider.calls == 1, "the shared index should be adopted, not re-probed"


@pytest.mark.asyncio
async def test_resync_never_overrides_an_explicit_rotation() -> None:
    """A guard whose dict points at a spent account still rotates forward."""
    provider_dict = _provider_dict("SPENT", "GOOD", index=0)
    provider = _ExhaustingProvider("SPENT", dead_keys={"SPENT"})
    guard = wrap_chat_provider(provider, provider_dict)

    assert await _drain(await guard.generate("s", [], [])) == "OK:GOOD"
    assert resolve_index(provider_dict) == 1
