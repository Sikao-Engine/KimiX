"""Multiple API keys per provider URL (account switching).

A provider JSON config may declare ``api_key`` as **one** string (the historic
shape) or as an **array** of strings (one per account)::

    {
      "url": "https://example.com/v1",
      "type": "openai_legacy",
      "api_key": ["sk-account-a", "sk-account-b"],
      "_cached_index": 1
    }

The active account is ``_cached_index % api_key_count`` -- ``_cached_index`` is
allowed to be **out of bounds** (even negative), so a rotation can keep
incrementing it forever without a modulo on write.  ``_cached_index`` is
persisted back into the config JSON file the provider came from, so the next
process starts on the account that last worked.

Rotation policy (see :func:`should_rotate_api_key`): when the same endpoint has
already exhausted its retries with an HTTP/connection failure, the next account
is tried on the *same* URL before any ``backup`` sub-provider is used -- a
second account is a much cheaper failover than a different model.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import orjson
from kosong.chat_provider import APIConnectionError, APIStatusError, APITimeoutError

__all__ = [
    "CACHED_INDEX_KEY",
    "SOURCE_PATH_KEY",
    "SOURCE_ROOT_KEY",
    "active_api_key",
    "activate_api_key",
    "advance_cached_index",
    "api_key_count",
    "can_install_api_key",
    "install_api_key_on_provider",
    "provider_api_key",
    "api_keys",
    "cached_index",
    "mask_api_key",
    "normalize_api_keys",
    "persist_cached_index",
    "resolve_index",
    "rotate_api_key",
    "set_cached_index",
    "should_rotate_api_key",
]

CACHED_INDEX_KEY = "_cached_index"
"""Provider-dict key remembering the active api key index (may be out of bounds)."""

SOURCE_PATH_KEY = "_source_path"
"""Provider-dict key holding the JSON config file this entry was loaded from."""

SOURCE_ROOT_KEY = "_source_root"
"""Provider-dict key marking the entry as its file's root provider."""

#: Marker keys that are kimix bookkeeping and must never be inherited by an
#: inline sub-provider entry (see ``config._SUB_PROVIDER_NO_INHERIT_KEYS``).
BOOKKEEPING_KEYS: frozenset[str] = frozenset({SOURCE_PATH_KEY, SOURCE_ROOT_KEY})

#: API status codes worth retrying with another account.  A deterministic client
#: error (400/404/422 ``invalid request``) fails identically on every account of
#: the same endpoint, so rotating there only burns the account list.
_ROTATE_STATUS_CODES: frozenset[int] = frozenset(
    {401, 402, 403, 408, 409, 425, 429, 500, 502, 503, 504, 529}
)

_write_lock = threading.Lock()


# ── Normalization / index resolution ───────────────────────────────────────


def normalize_api_keys(value: Any) -> list[str]:
    """Return *value* as a list of non-empty api key strings.

    Accepts a single string (historic shape), a list/tuple of strings, or
    ``None``.  Blank entries are dropped; non-string entries are ignored rather
    than raising, so a malformed config degrades to whatever is usable.
    """
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, (list, tuple)):
        keys: list[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                keys.append(item.strip())
        return keys
    return []


def api_keys(provider_dict: Any) -> list[str]:
    """All api keys declared by *provider_dict*, in configured order."""
    if not isinstance(provider_dict, dict):
        return []
    return normalize_api_keys(provider_dict.get("api_key"))


def api_key_count(provider_dict: Any) -> int:
    """How many api keys *provider_dict* declares (0 when unset)."""
    return len(api_keys(provider_dict))


def cached_index(provider_dict: Any) -> int:
    """The raw ``_cached_index`` of *provider_dict* (0 when unset/invalid).

    Deliberately un-normalized: out-of-bounds values are legal and meaningful
    (see the module docstring).
    """
    if not isinstance(provider_dict, dict):
        return 0
    raw = provider_dict.get(CACHED_INDEX_KEY, 0)
    if isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except ValueError:
            return 0
    return 0


def resolve_index(provider_dict: Any) -> int:
    """The real, in-bounds index: ``_cached_index % api_key_count``.

    Returns 0 when no api key is configured so callers never divide by zero.
    """
    count = api_key_count(provider_dict)
    if count <= 0:
        return 0
    return cached_index(provider_dict) % count


def active_api_key(provider_dict: Any) -> str:
    """The api key selected by ``_cached_index`` ("" when none is configured)."""
    keys = api_keys(provider_dict)
    if not keys:
        return ""
    return keys[cached_index(provider_dict) % len(keys)]


def mask_api_key(key: str) -> str:
    """A non-reversible display form of *key* (enough to tell accounts apart)."""
    key = key or ""
    if not key:
        return "<empty>"
    if len(key) <= 12:
        return f"{key[:2]}***"
    return f"{key[:6]}...{key[-4:]}"


def set_cached_index(provider_dict: Any, index: int) -> int:
    """Store *index* as ``_cached_index`` (positive modulo of the key count).

    Returns the stored value.  Using ``index % count`` keeps the persisted file
    small and predictable while still honoring an out-of-bounds value a user (or
    an older config) may have written there.
    """
    if not isinstance(provider_dict, dict):
        return 0
    count = api_key_count(provider_dict)
    if count <= 0:
        provider_dict[CACHED_INDEX_KEY] = 0
        return 0
    stored = int(index) % count
    provider_dict[CACHED_INDEX_KEY] = stored
    return stored


def advance_cached_index(provider_dict: Any, step: int = 1) -> int:
    """Advance ``_cached_index`` by *step* and return the new resolved index."""
    count = api_key_count(provider_dict)
    if count <= 0:
        return 0
    current = resolve_index(provider_dict)
    set_cached_index(provider_dict, current + step)
    return resolve_index(provider_dict)


# ── Persistence back into the source config JSON ───────────────────────────


def _source_path(provider_dict: Any) -> Path | None:
    if not isinstance(provider_dict, dict):
        return None
    if not provider_dict.get(SOURCE_ROOT_KEY):
        # An inline ``sub_providers`` entry shares its file with the root
        # provider: writing the root ``_cached_index`` for it would be wrong.
        return None
    raw = provider_dict.get(SOURCE_PATH_KEY)
    if not raw or not isinstance(raw, str):
        return None
    return Path(raw)


def persist_cached_index(provider_dict: Any, index: int | None = None) -> bool:
    """Write ``_cached_index`` into the config JSON *provider_dict* came from.

    Only the ``_cached_index`` element is touched; every other key (including
    the ``api_key`` array and any hand-written comment keys) is preserved
    verbatim.  Returns True when the file was updated.  A provider loaded from
    ``--config-json``/an in-memory dict has no source file: the index still
    rotates in memory and this returns False.

    Never raises: a read-only or concurrently rewritten config file must not
    break a conversation.  The write is a temp-file + ``os.replace`` so a crash
    cannot truncate the config.
    """
    path = _source_path(provider_dict)
    if path is None:
        return False
    value = set_cached_index(provider_dict, index if index is not None else cached_index(provider_dict))
    with _write_lock:
        try:
            data = orjson.loads(path.read_bytes())
            if not isinstance(data, dict):
                return False
            # Provenance check: only write when the file still holds the same
            # account list this dict came from. Otherwise a stale in-memory
            # copy (a planner/supervisor dict with the same ``_source_path``
            # but an older ``api_key`` array, or a config edited under us)
            # would overwrite a valid index with one that means nothing --
            # two sessions share a file but not a client, so the last writer
            # would otherwise win the *persisted* index.
            if data.get("api_key") != provider_dict.get("api_key"):
                return False
            if data.get(CACHED_INDEX_KEY) == value:
                return True
            data[CACHED_INDEX_KEY] = value
            payload = orjson.dumps(data, option=orjson.OPT_INDENT_2)
            # ``atomic_write_bytes`` picks a unique temp sibling and retries
            # ``os.replace`` on Windows sharing violations -- a config file that
            # an editor or another kimix process holds open must not make the
            # rotation silently non-durable.
            from kimi_cli.utils.io import atomic_write_bytes

            atomic_write_bytes(path, payload)
            return True
        except (OSError, orjson.JSONDecodeError, ValueError):
            return False


# ── Rotation policy ────────────────────────────────────────────────────────


def _error_chain(error: BaseException | None, *, limit: int = 8) -> Iterable[BaseException]:
    """Yield *error* plus its wrapped causes (bounded, cycle-safe)."""
    seen: set[int] = set()
    current: BaseException | None = error
    depth = 0
    while current is not None and depth < limit:
        if id(current) in seen:
            return
        seen.add(id(current))
        yield current
        depth += 1
        nxt: BaseException | None = None
        for attr in ("original_error", "__cause__", "__context__"):
            candidate = getattr(current, attr, None)
            if isinstance(candidate, BaseException) and candidate is not current:
                nxt = candidate
                break
        current = nxt


#: Statuses whose *body* may carry a throttling marker instead of a 429.  Some
    #: gateways answer 400/403/500 with ``{"code": "Throttling", ...}``.  The
    #: list is deliberately narrow: a 400/404/422 that merely *mentions*
    #: "quota" is a permanently broken request, and rotating on it would burn the
    #: whole account list (and persist a bogus ``_cached_index``) on every turn.
_THROTTLE_MARKER_STATUS_CODES: frozenset[int] = frozenset(
    {400, 402, 403, 408, 409, 425, 429, 500, 502, 503, 504, 529}
)

#: Free-text markers of a throttling/quota *response* (not of a malformed
#: request).  Matched only for :data:`_THROTTLE_MARKER_STATUS_CODES`.
_THROTTLE_MARKERS: tuple[str, ...] = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "throttl",
    "too many requests",
    "quota exceeded",
    "quota_exceeded",
    "insufficient_quota",
    "exceeded your current quota",
    "credit balance",
    # ── Command Code (GOAT/Pro/Max) plan exhaustion ─────────────────────────
    # Their provider API has no dedicated status code for a spent account: the
    # docs describe the *message* ("You've reached your 5-hour usage limit…",
    # "Insufficient credits.") and the CLI's own exit code 10.  A spent account
    # is exactly the case a second key fixes, so these must rotate.
    "usage limit",
    "insufficient credit",
    "insufficient_credit",
    "out of credits",
    "spending limit",
    "credits reach zero",
    "exceeded your usage",
    "quota exhausted",
    "quota_exhausted",
)


def should_rotate_api_key(error: BaseException | None) -> bool:
    """Whether *error* justifies retrying the same URL with another account.

    True for retryable HTTP statuses (auth/quota/throttle/5xx), throttling
    payloads on a status that plausibly carries one, connection failures and
    timeouts.  False for deterministic client errors and for no error at all.

    A 4xx that describes a malformed *request* (400/404/422) fails identically
    on every account of the same endpoint, so it must never rotate: doing so
    would exhaust the key list and, worse, rewrite ``_cached_index`` to an
    account that was never proven to work.

    A ``ChatProviderError`` carries **no** status code: the SDK converts an
    in-stream SSE ``{"error": {...}}`` payload into one, so a spent account can
    arrive as a plain message ("You've reached your 5-hour usage limit…"). Those
    are classified by message alone -- without it, a quota error delivered
    mid-stream would neither be rotated here nor retried by ``kimisoul``.
    """
    if error is None:
        return False
    for candidate in _error_chain(error):
        if isinstance(candidate, APIStatusError):
            if candidate.status_code in _ROTATE_STATUS_CODES:
                return True
            if candidate.status_code not in _THROTTLE_MARKER_STATUS_CODES:
                # Deterministic client error: rotating cannot help.
                continue
            message = str(candidate).lower()
            if any(marker in message for marker in _THROTTLE_MARKERS):
                return True
            continue
        if isinstance(candidate, (APIConnectionError, APITimeoutError)):
            return True
        if isinstance(candidate, (asyncio.TimeoutError, TimeoutError)):
            return True
        # Status-less provider error (in-stream SSE error payload): decide on the
        # message. Only the quota/throttle markers are accepted, so a genuinely
        # malformed-response complaint does not rotate.
        message = str(candidate).lower()
        if any(marker in message for marker in _THROTTLE_MARKERS):
            return True
    return False


async def _rebuild_session_on_provider(session: Any, provider_dict: dict[str, Any]) -> bool:
    """Point *session*'s live LLM at *provider_dict* (same URL, new key)."""
    try:
        from kimix.utils.prompting import _switch_session_provider
    except Exception:  # pragma: no cover - import cycle guard
        return False
    try:
        return bool(await _switch_session_provider(session, provider_dict))
    except Exception:
        return False


async def activate_api_key(session: Any, index: int) -> bool:
    """Make api key *index* the active account of *session*'s provider.

    Advances ``_cached_index``, rebuilds the session LLM on the same provider so
    the new key is actually used, and persists the index into the source config
    file.  When the session cannot be rebuilt (no real CLI/runtime, an
    ``--config-json`` provider, a closed session) the index is restored and
    False is returned, so a later retry never reuses a bogus rotation.
    """
    from kimix.utils.prompting import _get_active_provider_dict

    provider_dict = _get_active_provider_dict(session)
    if not isinstance(provider_dict, dict):
        return False
    count = api_key_count(provider_dict)
    if count <= 1:
        return False
    previous = cached_index(provider_dict)
    set_cached_index(provider_dict, index)
    if resolve_index(provider_dict) == previous % count:
        # Same account: nothing to rebuild.
        return False
    if not await _rebuild_session_on_provider(session, provider_dict):
        provider_dict[CACHED_INDEX_KEY] = previous
        return False
    persist_cached_index(provider_dict)
    return True


async def rotate_api_key(
    session: Any,
    *,
    exclude: Iterable[int] | None = None,
) -> int | None:
    """Switch *session* to the next usable api key; return its index or None.

    Walks forward from ``_cached_index`` and skips indexes in *exclude* (the
    accounts already tried for this request), so a request never loops on one
    account.  Returns ``None`` when the provider has fewer than two keys, every
    other index is excluded, or the switch could not be applied.
    """
    from kimix.utils.prompting import _get_active_provider_dict

    provider_dict = _get_active_provider_dict(session)
    if not isinstance(provider_dict, dict):
        return None
    count = api_key_count(provider_dict)
    if count <= 1:
        return None
    tried = set(exclude or ())
    current = resolve_index(provider_dict)
    for step in range(1, count + 1):
        candidate = (current + step) % count
        if candidate in tried:
            continue
        if await activate_api_key(session, candidate):
            return resolve_index(provider_dict)
    return None

# ── Bottom-of-loop rotation: installing a key on a live provider ─────────────
#
# Everything above rotates at a *turn* boundary. That is too late and too
# shallow for the case this feature exists for -- one account running out of
# plan usage mid-session -- because a sub-agent, planner or supervisor session
# is driven by the SDK directly and never reaches the turn-level failover.
# ``kimix.utils.api_key_guard`` therefore wraps ``ChatProvider.generate``, the
# single call every agent type funnels through; these helpers are what that
# guard uses to move a live provider onto another account.

#: Attribute used to remember the live key a provider last installed, so a
#: rotation only rewrites the client when the account actually moved.
_INSTALLED_KEY_ATTR = "_kimix_installed_api_key"

#: Constructor-field names that hold the key used to build a *future* client.
#: ``OpenAICompatibleProviderMixin`` (and ``Anthropic``, ``XAI``) lazily create
#: the SDK client from ``self._api_key``; ``kimi`` keeps it as ``api_key``. A
#: swap that only rewrites ``client.api_key`` is undone on the next step, because
#: ``KimiSoul`` calls ``generate`` on a per-step ``copy.copy`` clone whose
#: ``_client_instance`` is still ``None`` -- that clone rebuilds a client from
#: the stale field and goes straight back to the spent account.
_PROVIDER_KEY_FIELDS: tuple[str, ...] = ("_api_key", "api_key")


def _provider_client(chat_provider: Any) -> Any | None:
    """Return the SDK client object that carries the api key, if reachable.

    The OpenAI-family providers expose ``client``; the Anthropic one a private
    ``_client``. Anything else (echo/mock/scripted providers, and the Google
    GenAI/Vertex providers, which keep the key nowhere reachable) returns None,
    which makes rotation a no-op instead of an error.
    """
    for attr in ("client", "_client"):
        try:
            candidate = getattr(chat_provider, attr, None)
        except Exception:
            continue
        if candidate is not None and hasattr(candidate, "api_key"):
            return candidate
    return None


def can_install_api_key(chat_provider: Any) -> bool:
    """Whether :func:`install_api_key_on_provider` can move *chat_provider*.

    Used by the guard to decide whether wrapping is worth it at all: wrapping a
    provider whose key cannot be swapped would only cost it the
    ``RetryableChatProvider`` isinstance checks without ever rotating.
    """
    if _provider_client(chat_provider) is not None:
        return True
    return any(hasattr(chat_provider, field) for field in _PROVIDER_KEY_FIELDS)


def install_api_key_on_provider(chat_provider: Any, api_key: str) -> bool:
    """Point a **live** chat provider at *api_key* without rebuilding anything.

    Rewrites both the SDK client's ``api_key`` and the constructor field a later
    lazily-built client would read from.  Both are required: the live client
    serves the retry that follows immediately, while the constructor field keeps
    the switch sticky across ``copy.copy`` clones (``KimiSoul`` builds one per
    step via ``with_output_budget_cap``). Getting only the first was a bug: it
    made every *other* step fall back to the spent account.

    Editing in place keeps the same connection pool, streaming state and
    therefore the same session, which is what makes the switch invisible.

    Returns True when the key was installed, False when the provider has no
    reachable key at all.  Never raises.
    """
    client = _provider_client(chat_provider)
    installed = False
    if client is not None:
        try:
            client.api_key = api_key
            installed = True
        except Exception:
            installed = False
    for field in _PROVIDER_KEY_FIELDS:
        try:
            if hasattr(chat_provider, field):
                setattr(chat_provider, field, api_key)
                installed = True
        except Exception:
            continue
    if not installed:
        return False
    try:
        setattr(chat_provider, _INSTALLED_KEY_ATTR, api_key)
    except Exception:
        pass
    return True


def provider_api_key(chat_provider: Any) -> str | None:
    """Return the api key a live *chat_provider* is currently using, if known.

    This is the guard's source of truth for "which account is this provider
    actually on": ``_cached_index`` lives on a dict shared by every session, so
    it says what *some* session last chose, not what this client holds.
    """
    client = _provider_client(chat_provider)
    if client is not None:
        key = getattr(client, "api_key", None)
        if isinstance(key, str) and key:
            return key
    try:
        installed = getattr(chat_provider, _INSTALLED_KEY_ATTR, None)
    except Exception:
        installed = None
    if isinstance(installed, str) and installed:
        return installed
    for field in _PROVIDER_KEY_FIELDS:
        try:
            value = getattr(chat_provider, field, None)
        except Exception:
            continue
        if isinstance(value, str) and value:
            return value
    return None
