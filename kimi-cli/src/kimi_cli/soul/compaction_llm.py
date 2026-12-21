"""Dedicated LLM resolution for background compaction (MiniMax Code §3.5).

Background compaction is a *bulk* LLM call (a full-history summarization). Even
with :class:`~kimi_cli.soul.request_gate.LLMRequestGate` guaranteeing the
interactive turn always wins the provider slot, running that bulk call on the
same provider/key as the conversation still doubles the prefill cost and, on
providers that throttle per key, forces the interactive request to wait for a
rate-limit window.

Embedders (the ``kimix`` CLI) can therefore declare a dedicated provider for
compaction — typically a cheaper/faster model on a separate key — via a
``sub_providers`` entry whose ``role`` matches
``loop_control.async_compaction_provider_role`` (default ``"compaction"``).

This module holds the registration hook so ``kimi_cli`` itself stays free of
embedder dependencies:

* :func:`set_compaction_llm_factory` registers a ``factory(role) -> LLM | None``.
* :func:`resolve_compaction_llm` resolves (and caches) the LLM for a role,
  degrading to ``None`` on any failure — compaction then falls back to the
  interactive LLM, so a missing/broken provider never breaks a turn.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kimi_cli.utils.logging import logger

CompactionLLMFactory = Callable[[str], "Any | None"]
"""Factory returning an ``LLM`` for a sub-provider role, or None if undeclared."""

_factory: CompactionLLMFactory | None = None
_cache: dict[str, Any | None] = {}
_resolution_failures: dict[str, str] = {}


def set_compaction_llm_factory(factory: CompactionLLMFactory | None) -> None:
    """Register (or clear, with ``None``) the embedder's compaction-LLM factory."""
    global _factory
    _factory = factory
    _cache.clear()
    _resolution_failures.clear()


def clear_compaction_llm_factory() -> None:
    """Remove the registered factory and drop every cached LLM."""
    set_compaction_llm_factory(None)


def resolve_compaction_llm(role: str | None) -> Any | None:
    """Return the dedicated compaction LLM for *role*, or ``None``.

    ``None`` means "no dedicated provider": callers must fall back to the
    interactive LLM. Resolution never raises and is cached per role, including
    the negative result, so a missing role costs one dictionary lookup.
    """
    normalized = (role or "").strip()
    if not normalized or normalized in {"off", "none", "interactive"}:
        return None
    if _factory is None:
        return None
    if normalized in _cache:
        return _cache[normalized]
    try:
        llm = _factory(normalized)
    except Exception as exc:  # noqa: BLE001 — a provider typo must never break a turn
        _resolution_failures[normalized] = f"{type(exc).__name__}: {exc}"
        logger.warning(
            "Cannot build dedicated compaction LLM for role '{role}': {err}",
            role=normalized,
            err=_resolution_failures[normalized],
        )
        llm = None
    if llm is None:
        logger.debug(
            "No dedicated compaction provider declared for role '{role}'; "
            "background compaction uses the interactive LLM",
            role=normalized,
        )
        # Never cache a negative/failed resolution: a transient OAuth/setup
        # failure must be retried on a later turn rather than pinned for life.
        return None
    _resolution_failures.pop(normalized, None)
    _cache[normalized] = llm
    return llm


def resolved_compaction_llm(role: str | None) -> Any | None:
    """Return an already-resolved LLM without triggering a new resolution."""
    normalized = (role or "").strip()
    if not normalized or normalized in {"off", "none", "interactive"}:
        return None
    return _cache.get(normalized)


def resolution_failure(role: str | None) -> str | None:
    """Return the recorded resolution error for *role*, if any (diagnostics)."""
    normalized = (role or "").strip()
    return _resolution_failures.get(normalized) if normalized else None


__all__ = [
    "CompactionLLMFactory",
    "clear_compaction_llm_factory",
    "resolution_failure",
    "resolve_compaction_llm",
    "resolved_compaction_llm",
    "set_compaction_llm_factory",
]