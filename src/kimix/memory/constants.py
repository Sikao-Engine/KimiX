"""RepoMem constants (mirrored in C++ runtime/memory)."""

from __future__ import annotations

from .native_bridge import memory_compat

_c = memory_compat()

KINDS: tuple[str, ...] = tuple(_c.KINDS)
LIFECYCLES: tuple[str, ...] = tuple(_c.LIFECYCLES)
TRUST_LEVELS: tuple[str, ...] = tuple(_c.TRUST_LEVELS)
ANCHOR_KINDS: tuple[str, ...] = tuple(_c.ANCHOR_KINDS)
WATCH_SCOPES: tuple[str, ...] = tuple(_c.WATCH_SCOPES)
ANCHOR_RELS: tuple[str, ...] = tuple(_c.ANCHOR_RELS)
ANCHOR_ROLES: tuple[str, ...] = tuple(_c.ANCHOR_ROLES)
ANCHOR_STRENGTHS: tuple[str, ...] = tuple(_c.ANCHOR_STRENGTHS)
LINK_RELS: tuple[str, ...] = tuple(_c.LINK_RELS)
FEEDBACK_SIGNALS: tuple[str, ...] = tuple(_c.FEEDBACK_SIGNALS)
HINT_LEVELS: tuple[str, ...] = tuple(_c.HINT_LEVELS)
IMPACT_ACTIONS: tuple[str, ...] = tuple(_c.IMPACT_ACTIONS)
WORD_BM25_WEIGHTS: tuple[float, ...] = tuple(_c.WORD_BM25_WEIGHTS)
RRF_K: float = float(_c.RRF_K)
CHANNEL_WEIGHTS: dict[str, float] = dict(_c.CHANNEL_WEIGHTS)
FRESHNESS_FACTORS: dict[str, float] = dict(_c.FRESHNESS_FACTORS)

SCHEMA_VERSION = 1
DEFAULT_TOKEN_BUDGET = 2000
MAX_OBS_SNAPSHOTS = 32
MAX_SNAPSHOT_FILES = 2000
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_EXCERPT_CHARS = 4096
MAX_DIFF_EXCERPT_CHARS = 64 * 1024
MAX_DIFF_PROMPT_CHARS = 16000

GIT_TIMEOUT_SECONDS = 10
GIT_ENV = {
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
    "LC_ALL": "C",
}
