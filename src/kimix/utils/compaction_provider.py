"""Dedicated background-compaction provider for the kimix CLI.

Background compaction (``kimi_cli.soul.async_compaction``) is a bulk LLM call:
it re-sends the whole (pruned) conversation to produce a summary. Running it on
the interactive provider doubles the prefill cost and, on proxies that throttle
per key, makes the bulk request compete with the user's own turn.

The core already guarantees interactivity (``kimi_cli.soul.request_gate``: a
user request always preempts background work), and this module adds the second
half: if the provider JSON declares a sub-provider with role ``compaction``, the
background summarization runs there instead of on the interactive model::

    {
      "model": "kimi-for-coding", "type": "kimi", ...,
      "sub_providers": [
        {"role": "sub_agent",   "json": "qwen_flash.json"},
        {"role": "compaction",  "json": "ds_ali.json"}
      ]
    }

Selection is driven by ``loop_control.async_compaction_provider_role`` (default
``"compaction"``); ``"off"`` / ``"none"`` / ``"interactive"`` disables the
dedicated path. When no such role is declared, compaction falls back to the
interactive LLM — a missing provider never breaks a turn.
"""

from __future__ import annotations

import threading
from typing import Any

_lock = threading.Lock()
_registered = False


def build_compaction_llm(role: str) -> Any:
    """Build the ``LLM`` declared for *role*, or ``None`` when it is absent.

    Raises nothing that the caller does not already guard: resolution in
    :mod:`kimi_cli.soul.compaction_llm` is failure-isolated.
    """
    import kimix.base as base

    provider_dict = base.get_default_sub_provider(role)
    if not isinstance(provider_dict, dict) or not provider_dict:
        return None

    from kimi_cli.llm import create_llm

    from kimix.utils.config import _create_config

    cfg, _ = _create_config(dict(provider_dict))
    if cfg.provider is None or cfg.model is None:
        return None
    return create_llm(
        cfg.provider,
        cfg.model,
        session_id=None,
        thinking=base._default_thinking,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        thinking_effort=cfg.thinking_effort,
        custom_provider_feature=cfg.custom_provider_feature,
    )


def register_compaction_provider() -> bool:
    """Register the kimix compaction-provider factory with the core (idempotent).

    Returns True when the factory is (now) registered.
    """
    global _registered
    with _lock:
        if _registered:
            return True
        try:
            from kimi_cli.soul.compaction_llm import set_compaction_llm_factory

            set_compaction_llm_factory(build_compaction_llm)
        except Exception:  # pragma: no cover - older core without the hook
            return False
        _registered = True
        return True


def unregister_compaction_provider() -> None:
    """Drop the factory and every cached compaction LLM (tests / re-config)."""
    global _registered
    with _lock:
        try:
            from kimi_cli.soul.compaction_llm import clear_compaction_llm_factory

            clear_compaction_llm_factory()
        except Exception:  # pragma: no cover
            pass
        _registered = False


__all__ = [
    "build_compaction_llm",
    "register_compaction_provider",
    "unregister_compaction_provider",
]