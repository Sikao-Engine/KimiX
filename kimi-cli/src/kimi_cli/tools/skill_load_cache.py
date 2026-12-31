"""Per-session cache of skills whose full ``SKILL.md`` was already returned.

Attached to the session object, with a fallback dict keyed by ``id(session)``
for slotted sessions that reject attribute assignment. Cleared together with
the read cache at compaction/context-reset boundaries.

Values are :class:`~kimi_cli.tools.result_dedup_cache.DedupEntry` records
carrying turn / history_len / token metadata; plain ``True`` values remain
supported for backward compatibility.
"""

from __future__ import annotations

from typing import Any

from kimi_cli.tools.result_dedup_cache import DedupEntry

# (runtime id, runtime scope label, normalized skill name, mtime_ns, size)
SkillLoadKey = tuple[int, str, str, int, int]
SkillLoadValue = bool | dict[str, Any] | DedupEntry

_FALLBACK_CACHES: dict[int, dict[SkillLoadKey, SkillLoadValue]] = {}


def get_skill_load_cache(
    session: Any | None,
) -> dict[SkillLoadKey, SkillLoadValue] | None:
    """Return (lazily creating) the session's skill-load cache."""
    if session is None:
        return None
    try:
        existing = getattr(session, "skill_load_cache", None)
        if isinstance(existing, dict):
            return existing
        fallback = _FALLBACK_CACHES.get(id(session))
        if fallback is not None:
            return fallback
        cache: dict[SkillLoadKey, SkillLoadValue] = {}
        try:
            setattr(session, "skill_load_cache", cache)
        except Exception:
            _FALLBACK_CACHES[id(session)] = cache
        return cache
    except Exception:
        return None


def clear_skill_load_cache(session: Any | None) -> None:
    """Clear the session skill-load cache (compaction/context reset hook)."""
    if session is None:
        return
    try:
        cache = getattr(session, "skill_load_cache", None)
        if isinstance(cache, dict):
            cache.clear()
            return
        fallback = _FALLBACK_CACHES.get(id(session))
        if fallback is not None:
            fallback.clear()
    except Exception:
        pass
