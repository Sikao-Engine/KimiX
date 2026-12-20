"""Bottom-of-loop api key rotation for every agent type.

Why this exists
---------------
:mod:`kimix.utils.api_keys` rotates an account when a *turn* has already
failed.  That is enough for the top-level ``prompt()`` call, but it is the
wrong layer for the case multi-account support is really for: one account
running out of plan usage **in the middle of a session**.  Three things go
wrong at the turn layer:

* a sub-agent, planner or supervisor session is driven by the SDK directly
  (``kimi_cli.tools.subagent`` calls ``utils.prompt_async``), and the inner
  agent loop is retried by ``kimisoul`` -- a failed step there propagates as a
  tool error to the parent, which is exactly the "top level can feel it"
  failure this feature must avoid;
* by the time the turn has failed the user has already seen an error line;
* a turn-level switch rebuilds the whole LLM and restarts the session, so it
  cannot happen while a step is in flight.

Every agent type -- main, sub-agent, planner, supervisor, compaction -- gets
its model output through exactly one method, ``ChatProvider.generate``
(called from ``kosong/_generate.py``).  Wrapping that method puts the switch
at the true bottom of the agent loop.

Two things make the switch harder than they look
------------------------------------------------
**The provider is cloned every step.**  ``KimiSoul`` calls ``generate`` on a
fresh ``copy.copy`` of the provider (``with_output_budget_cap`` ->
``clone_provider_with_generation_kwargs``).  The clone's ``_client_instance`` is
still ``None``, so it builds a *new* SDK client from ``_api_key`` -- which means
a swap that only rewrites ``client.api_key`` is undone on the very next step.
``install_api_key_on_provider`` therefore rewrites the constructor field too,
and :meth:`ApiKeyRotationGuard.generate` re-asserts the account the shared dict
points at before each attempt.

**``_cached_index`` is shared, the client is not.**  The provider dict is
process-global (``base._default_provider``; every session, sub-agent and
planner holds the same object), but each session owns its own client.  So the
dict index says what *some* session last chose, not what this client holds;
the guard seeds its "already tried" set from the live client key instead.

How the switch stays invisible
------------------------------
Nothing is rebuilt.  The live client's key is rewritten in place, keeping the
same connection pool, session and conversation, and the *same* ``generate``
call is retried.

Failure isolation
-----------------
A rotation problem must never break a turn, so every bookkeeping step here
swallows its own exceptions.  When no other account is available the original
error is re-raised unchanged, preserving the previous behaviour.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from kimi_cli.llm import LoopDetectedError
from kimix.utils.api_keys import (
    api_key_count,
    api_keys,
    can_install_api_key,
    install_api_key_on_provider,
    persist_cached_index,
    provider_api_key,
    resolve_index,
    set_cached_index,
    should_rotate_api_key,
)

__all__ = ["ApiKeyRotationGuard", "wrap_chat_provider"]

logger = logging.getLogger(__name__)

#: Exceptions that are control flow, not failures: rotating on a cancellation
#: would burn every account and persist a key that was never proven to work.
_NON_ROTATABLE = (
    asyncio.CancelledError,
    KeyboardInterrupt,
    GeneratorExit,
    LoopDetectedError,
)


class ApiKeyRotationGuard:
    """A ``ChatProvider`` proxy that rotates accounts at the step boundary.

    Delegates every attribute to the wrapped provider and intercepts only
    :meth:`generate`.
    """

    def __init__(self, inner: Any, provider_dict: dict[str, Any]) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_provider_dict", provider_dict)

    # ── identity: stay a drop-in ChatProvider ───────────────────────────────

    @property
    def __class__(self) -> type:  # type: ignore[override]
        """Report the wrapped provider's class.

        ``runtime_checkable`` protocols check static attributes and ignore
        ``__getattr__``, so without this ``isinstance(guard, ChatProvider)`` and
        ``isinstance(guard, RetryableChatProvider)`` are both False -- which
        silently disabled connection recovery (``kimisoul`` gates
        ``on_retryable_error`` on that isinstance) for exactly the multi-account
        configs. ``kimi_cli.auth.oauth`` also asserts ``isinstance(..., Kimi)``.
        Faking ``__class__`` makes every such probe take the inner provider's
        branch while ``type(guard)`` still reports the guard.
        """
        return type(self.inner)

    # ── provider passthrough ────────────────────────────────────────────────

    def __getattr__(self, name: str) -> Any:
        # Only reached for names not found on the guard itself, so every
        # provider attribute (and the SDK's duck-typed probes) keeps working.
        attribute = getattr(self.inner, name)
        if name.startswith("with_") and callable(attribute):
            # ``with_thinking`` / ``with_generation_kwargs`` /
            # ``with_parallel_tool_calls`` / ``with_extra_body`` all return a
            # *new* provider. An unwrapped copy would silently lose rotation
            # for every later step, so keep the guard around any of them.
            return lambda *args, **kwargs: ApiKeyRotationGuard(
                attribute(*args, **kwargs), self.provider_dict
            )
        return attribute

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.inner, name, value)

    @property
    def inner(self) -> Any:
        """The wrapped provider (exposed for tests and diagnostics)."""
        return object.__getattribute__(self, "_inner")

    @property
    def provider_dict(self) -> dict[str, Any]:
        """The provider dict whose ``api_key`` array this guard rotates."""
        return object.__getattribute__(self, "_provider_dict")

    # ── the actual rotation ────────────────────────────────────────────────

    def _live_index(self) -> int | None:
        """Index of the account this provider's client is actually using."""
        live = provider_api_key(self.inner)
        if not live:
            return None
        try:
            return api_keys(self.provider_dict).index(live)
        except ValueError:
            return None

    def _next_index(self, tried: set[int]) -> int | None:
        """Return the next untried account index, or None when all were tried."""
        count = api_key_count(self.provider_dict)
        if count <= 1:
            return None
        current = self._live_index()
        if current is None:
            current = resolve_index(self.provider_dict)
        for step in range(1, count + 1):
            candidate = (current + step) % count
            if candidate not in tried:
                return candidate
        return None

    def _apply(self, index: int) -> bool:
        """Make *index* the live account of the wrapped provider."""
        keys = api_keys(self.provider_dict)
        if not 0 <= index < len(keys):
            return False
        key = keys[index]
        if not key:
            return False
        if not install_api_key_on_provider(self.inner, key):
            return False
        set_cached_index(self.provider_dict, index)
        # Persist so the next step and the next process start here. A read-only
        # config file only costs us the write, never the switch.
        persist_cached_index(self.provider_dict)
        return True

    async def _rotate(self, error: BaseException, tried: set[int]) -> bool:
        """Switch to the next usable account. Returns True when it changed."""
        if not should_rotate_api_key(error):
            return False
        live = self._live_index()
        tried.add(live if live is not None else resolve_index(self.provider_dict))
        index = self._next_index(tried)
        while index is not None:
            if self._apply(index):
                logger.debug(
                    "api key rotation at step boundary: now #%d (%s)",
                    index,
                    self.provider_dict.get("url") or self.provider_dict.get("base_url", ""),
                )
                return True
            tried.add(index)
            index = self._next_index(tried)
        return False

    def _resync(self) -> None:
        """Re-assert the account the shared dict points at on *this* provider.

        Each step runs on a ``copy.copy`` clone that rebuilds its SDK client from
        ``_api_key``. When a sibling session (sub-agent, planner) rotated the
        shared dict, the clone would otherwise go back to the spent account --
        and the guard's "current" index would disagree with its client.
        """
        keys = api_keys(self.provider_dict)
        if not keys:
            return
        index = resolve_index(self.provider_dict)
        if not 0 <= index < len(keys) or not keys[index]:
            return
        if provider_api_key(self.inner) == keys[index]:
            return  # already on the shared account
        install_api_key_on_provider(self.inner, keys[index])

    async def generate(
        self,
        system_prompt: str,
        tools: Any,
        history: Any,
    ) -> Any:
        """Call the model, silently switching account on exhaustion.

        Retries the *same* provider until an account succeeds or every account
        has been tried; then the last error propagates exactly as before.

        Mid-stream failures (the stream is iterated by the caller, outside this
        method) are handled by :meth:`_iterate_with_rotation`.
        """
        tried: set[int] = set()
        while True:
            try:
                self._resync()
                stream = await self.inner.generate(system_prompt, tools, history)
            except _NON_ROTATABLE:
                raise
            except Exception as error:
                if not await self._rotate(error, tried):
                    raise
                continue
            return _RotatingStream(stream, self, tried, (system_prompt, tools, history))

    async def _iterate_with_rotation(
        self,
        stream: Any,
        tried: set[int],
        request: tuple[Any, Any, Any],
        emitted: list[Any],
    ) -> Any:
        """Iterate *stream*, rotating once when it fails before any output.

        A spent Command Code account can surface as an SSE error payload, which
        the SDK raises while the caller iterates the returned stream -- outside
        ``generate``.  A retry is only safe when nothing was handed to the caller
        yet (no partial text, no tool call), so this only rotates when *emitted*
        is empty; otherwise the error propagates unchanged.
        """
        while True:
            try:
                async for part in stream:
                    emitted.append(part)
                    yield part
                return
            except _NON_ROTATABLE:
                raise
            except Exception as error:
                if emitted or not await self._rotate(error, tried):
                    raise
                system_prompt, tools, history = request
                stream = await self.inner.generate(system_prompt, tools, history)


class _RotatingStream:
    """Async iterator over a ``StreamedMessage`` that can rotate mid-stream.

    Implements only what the SDK actually uses (``__aiter__`` plus attribute
    delegation), so ``_generate.py`` keeps seeing a normal stream.
    """

    def __init__(
        self,
        stream: Any,
        guard: ApiKeyRotationGuard,
        tried: set[int],
        request: tuple[Any, Any, Any],
    ) -> None:
        self._stream = stream
        self._guard = guard
        self._tried = tried
        self._request = request

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    def __aiter__(self) -> Any:
        # ``emitted`` is per-iteration: once a part has been delivered a retry
        # could duplicate output, so rotation stops being safe.
        return self._guard._iterate_with_rotation(
            self._stream, self._tried, self._request, []
        )


def wrap_chat_provider(chat_provider: Any, provider_dict: dict[str, Any] | None) -> Any:
    """Return a rotation-guarded *chat_provider*, or the provider unchanged.

    Wrapping is skipped -- and the provider returned as-is -- when there is
    nothing to rotate to or no way to install a key: no provider dict, a single
    key, or a provider whose key is not reachable (echo/mock/scripted, and the
    Google GenAI/Vertex providers).  That keeps every single-account
    configuration behaviourally identical to before.
    """
    try:
        if not isinstance(provider_dict, dict):
            return chat_provider
        if api_key_count(provider_dict) <= 1:
            return chat_provider
        if isinstance(chat_provider, ApiKeyRotationGuard):
            # Already guarded: keep it if it belongs to the same provider dict,
            # otherwise re-wrap so the guard tracks the live array.
            if chat_provider.provider_dict is provider_dict:
                return chat_provider
            return ApiKeyRotationGuard(chat_provider.inner, provider_dict)
        if not can_install_api_key(chat_provider):
            logger.debug(
                "api key rotation not installed: provider has no reachable api key"
            )
            return chat_provider
        return ApiKeyRotationGuard(chat_provider, provider_dict)
    except Exception:  # pragma: no cover - defence in depth
        logger.debug("api key guard not installed", exc_info=True)
        return chat_provider