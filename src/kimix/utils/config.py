from __future__ import annotations

from typing import Any
import os
import sys
from pathlib import Path
import orjson
import kimix.base as base
lazy from kimi_cli.config import BackgroundConfig, LoopControl, SecretStr, NotificationConfig, MCPConfig, OAuthRef, OpenAISettings  # type: ignore[attr-defined]
lazy from kimi_agent_sdk import Config
lazy from . import _globals


# ── Provider validation constants ──────────────────────────────────────────

_REQUIRED_PROVIDER_KEYS: tuple[str, ...] = ("type", "max_context_size", "model", "url")


# Canonical sub-provider role names.
# - ``sub_agent``: default role for the Agent / subagent tool and summarization
# - ``planner``: dedicated role for /plan mode
# - ``researcher``: read-only child session for the research tool
# - ``backup``: failover role used when the main agent LLM provider fails after
#   retries (switches to backup provider and resumes the session)
_BACKUP_ROLE: str = "backup"
SUB_PROVIDER_ROLES: tuple[str, ...] = ("sub_agent", "planner", "researcher", _BACKUP_ROLE)

# Role-specific sub-provider flags accepted on the CLI, e.g.
# ``kimix --config=main.json --sub_agent=sub.json --planner=plan.json``.
# Each flag behaves like a ``{"role": <role>, "json": <path>}`` entry in
# ``sub_providers``, except that the file is looked up with
# :func:`_resolve_config_file` (the same search order as ``--config``) and the
# CLI entry has higher priority than any same-role ``sub_provider`` /
# ``sub_providers`` entry from the main config.
CLI_SUB_PROVIDER_ROLES: tuple[str, ...] = ("sub_agent", "planner", "researcher")


# Priority for picking a sub_provider as the main provider when root lacks 'model'.
# Earlier values in the tuple have higher priority.
# "researcher" is deliberately last: a researcher sub-provider must never
# become the main-provider fallback ahead of the general-purpose roles.
# "backup" is intentionally excluded: a backup provider is reserved solely for
# main-provider failover and must never become the initial primary provider.
_SUB_PROVIDER_PICK_PRIORITY: tuple[str | None, ...] = (None, "sub_agent", "planner", "researcher")


# Default agent JSON manifest for role-specific child sessions, relative to
# ``base._default_agent_file_dir``. A tool that creates a child session for a
# known role can use this instead of hardcoding the manifest path. The
# ``researcher`` role backs the research tool's read-only child session.
_ROLE_DEFAULT_AGENT_FILES: dict[str, str] = {
    "researcher": "agent_readonly.json",
}


# Role fallback order for child-session provider lookup: when a role has no
# dedicated sub-provider, it borrows the next role's sub-provider before
# falling back to the main default provider. The ``researcher`` role backs the
# read-only ``research`` tool; without its own entry it shares ``sub_agent``.
_ROLE_PROVIDER_FALLBACKS: dict[str, tuple[str, ...]] = {
    "researcher": ("sub_agent",),
}


# Keys that identify a specific provider entry and must never be inherited
# from the top-level config into sub-providers.  The api-key bookkeeping keys
# are included: inheriting ``_source_path``/``_source_root`` would make an
# inline sub-provider's rotation persist into the *root* provider's JSON file.
_SUB_PROVIDER_NO_INHERIT_KEYS: frozenset[str] = frozenset(
    {"model", "model_name", "name", "role", "_source_path", "_source_root"}
)

# Provider-specific auth/transport keys that must not be inherited when a
# sub-provider explicitly declares a different ``type`` than the root config.
_CROSS_TYPE_NO_INHERIT_KEYS: frozenset[str] = frozenset({"oauth", "openai_settings"})


# Key marking a sub-provider entry as a link to another JSON config file, e.g.
# ``{"role": "sub_agent", "json": "subagent.json"}``.
_SUB_PROVIDER_LINK_KEY: str = "json"

# Keys stripped from a linked config's root before it becomes a sub-provider
# entry: the nested sub-provider fields are ignored (links do not recurse) and
# a root-level ``json`` key has no meaning outside a link entry.
_LINKED_CONFIG_DROP_KEYS: frozenset[str] = frozenset(
    {"sub_provider", "sub_providers", _SUB_PROVIDER_LINK_KEY}
)


# ── Sub-provider normalization ─────────────────────────────────────────────


def _inherit_sub_provider_defaults(
    config_data: dict[str, Any],
    sub_provider: Any,
    sub_providers: Any,
) -> None:
    """Fill missing keys in each sub-provider entry from the top-level config.

    Any key present in ``config_data`` (except identity keys such as ``model``
    and ``role``) is copied into a sub-provider entry only when that entry does
    not already define the key. Mutates the raw sub-provider entries in place
    so that later normalization/validation sees the inherited values.
    """
    if not config_data:
        return
    defaults = {
        k: v for k, v in config_data.items() if k not in _SUB_PROVIDER_NO_INHERIT_KEYS
    }
    if not defaults:
        return

    main_type = config_data.get("type")

    def _fill(entry: Any) -> None:
        if isinstance(entry, dict):
            entry_type = entry.get("type")
            cross_type = bool(main_type and entry_type and entry_type != main_type)
            for key, value in defaults.items():
                if cross_type and key in _CROSS_TYPE_NO_INHERIT_KEYS:
                    continue
                entry.setdefault(key, value)

    for src in (sub_provider, sub_providers):
        if isinstance(src, dict):
            _fill(src)
        elif isinstance(src, list):
            for entry in src:
                _fill(entry)


def _normalize_sub_providers(
    sub_provider: Any,
    sub_providers: Any,
) -> list[dict[str, Any]]:
    """Normalize ``sub_provider`` and ``sub_providers`` into a flat list.

    Each entry is validated to be a dict with required provider keys.
    Missing or empty ``role`` defaults to ``sub_agent``.
    """
    from kimix.ui.printing import print_debug, print_warning

    raw_entries: list[Any] = []
    for src in (sub_provider, sub_providers):
        if src is None:
            continue
        if isinstance(src, dict):
            raw_entries.append(src)
        elif isinstance(src, list):
            raw_entries.extend(src)
        else:
            print_warning(f"Ignoring invalid sub_provider value of type {type(src).__name__}")

    normalized: list[dict[str, Any]] = []
    seen_roles: set[str] = set()
    for entry in raw_entries:
        if not isinstance(entry, dict):
            print_warning("Ignoring invalid sub_provider entry: expected dict")
            continue
        missing = [k for k in _REQUIRED_PROVIDER_KEYS if k not in entry]
        if missing:
            print_warning(
                f"Ignoring invalid sub_provider entry (missing keys: {', '.join(missing)})"
            )
            continue
        role = entry.get("role")
        if not role:
            entry = dict(entry)
            entry["role"] = "sub_agent"
        role = entry["role"]
        if role in seen_roles and role != "backup":
            print_debug(f"Multiple sub_providers with role '{role}'; using first match")
        seen_roles.add(role)
        normalized.append(entry)
    return normalized


def _pick_main_from_sub_providers(
    config_data: dict[str, Any],
    sub_provider: Any,
    sub_providers: Any,
) -> None:
    """If ``config_data`` lacks a ``model`` key, pick a sub_provider as the main provider.

    Priority (highest first):
      1. Entry with no ``role`` key (or empty role)
      2. Entry with ``role = "sub_agent"``
      3. Entry with ``role = "planner"``
      4. Entry with ``role = "researcher"`` (read-only role; always last)

    Mutates ``config_data`` in place by copying all non-``role`` keys from the winner.
    """
    from kimix.ui.printing import print_debug

    if "model" in config_data:
        return

    # Collect raw entries (pre-normalization) to distinguish "no role" from explicit roles.
    raw_entries: list[dict[str, Any]] = []
    for src in (sub_provider, sub_providers):
        if src is None:
            continue
        if isinstance(src, dict):
            raw_entries.append(src)
        elif isinstance(src, list):
            raw_entries.extend(src)

    picked: dict[str, Any] | None = None
    for role_priority in _SUB_PROVIDER_PICK_PRIORITY:
        if picked is not None:
            break
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            if role_priority is None:
                # no-role: entry has no 'role' key or role is empty/falsy
                if not entry.get("role"):
                    picked = entry
                    break
            else:
                if entry.get("role") == role_priority:
                    picked = entry
                    break

    if picked is not None:
        for k, v in picked.items():
            if k != "role":
                config_data[k] = v
        # An inline sub-provider shares the root's JSON file, so writing the root
        # ``_cached_index`` would rotate an account selector that the next load
        # overwrites from the still-present inline entry.  A linked entry carries
        # its own ``_source_path`` and is safe to persist into.  Record which case
        # this is, so ``_mark_root_provider_source`` can refuse the inline one.
        from kimix.utils.api_keys import SOURCE_PATH_KEY

        if not str(picked.get(SOURCE_PATH_KEY) or "").strip():
            config_data.pop(SOURCE_PATH_KEY, None)
            config_data["_promoted_inline"] = True
        print_debug(
            f"Picked sub_provider (role='{picked.get('role', '')}') "
            f"as main provider (no 'model' in root)."
        )


# ── Sub-provider identity: is the child on a different LLM? ────────────────
#
# A sub-provider entry may point at a cheaper model than the main agent:
# smaller weights, less knowledge, weaker reasoning, more likely to fail. Tools
# that delegate work to a child session compare the two providers here, warn
# the parent agent in their tool description, and seed the child's system
# prompt with the resulting capability gap.


_PROVIDER_ENDPOINT_KEYS: tuple[str, ...] = ("url", "base_url")


def provider_identity(provider: Any) -> tuple[str, str, str]:
    """Return the ``(type, model, endpoint)`` identity of a provider entry.

    Two entries with the same identity name the same LLM, so a sub-provider with
    a different identity is a different (usually cheaper, weaker) model. A
    missing or malformed entry yields empty components instead of raising.
    """
    if not isinstance(provider, dict):
        return ("", "", "")
    endpoint = ""
    for key in _PROVIDER_ENDPOINT_KEYS:
        value = provider.get(key)
        if value:
            endpoint = str(value).strip().rstrip("/").lower()
            break
    return (
        str(provider.get("type") or "").strip().lower(),
        str(provider.get("model") or "").strip(),
        endpoint,
    )


def is_different_provider(a: Any, b: Any) -> bool:
    """True when *a* and *b* describe different LLMs (see :func:`provider_identity`)."""
    return provider_identity(a) != provider_identity(b)


def resolve_role_provider(
    role: str = "sub_agent",
    main_provider: Any = None,
) -> dict[str, Any] | None:
    """Resolve the provider for *role*, following role fallbacks to the main provider.

    Lookup order:
      1. The first sub-provider matching *role*.
      2. Sub-providers for any fallback roles in ``_ROLE_PROVIDER_FALLBACKS``
         (``researcher`` falls back to ``sub_agent`` when not configured).
      3. ``main_provider`` when provided, otherwise ``base._default_provider``.

    Returns ``None`` when no sub-provider matches and no main provider dict is
    available.
    """
    for candidate in (role, *_ROLE_PROVIDER_FALLBACKS.get(role, ())):
        sub_provider = base.get_default_sub_provider(candidate)
        if isinstance(sub_provider, dict):
            return sub_provider
    main = main_provider if main_provider is not None else base._default_provider
    return main if isinstance(main, dict) else None


def sub_provider_differs(role: str = "sub_agent", main_provider: Any = None) -> bool:
    """True when the provider resolved for *role* runs a different LLM than the main agent.

    Role fallbacks apply (``researcher`` -> ``sub_agent`` -> main provider), so
    a research child inheriting a cheaper ``sub_agent`` provider is still
    reported as running on a different model.

    Args:
        role: Sub-provider role to resolve (default: the sub-agent role).
        main_provider: The main agent's provider entry; defaults to the
            process-wide one (``base._default_provider``).

    Returns:
        ``False`` when no sub-provider matched (the role resolves to the main
        provider itself) or when either side is unknown -- "no comparison
        possible" is not evidence of a weaker model.
    """
    main = main_provider if main_provider is not None else base._default_provider
    if not isinstance(main, dict):
        return False
    resolved = resolve_role_provider(role, main)
    if not isinstance(resolved, dict):
        return False
    return is_different_provider(resolved, main)


def get_backup_providers() -> list[dict[str, Any]]:
    """Return all configured ``backup`` sub-providers in declaration order."""
    return base.get_default_sub_providers_by_role(_BACKUP_ROLE)


# ── Sub-provider JSON links ────────────────────────────────────────────────
#
# A sub-provider entry may point at another JSON config file instead of
# inlining the provider fields::
#
#     "sub_providers": [
#         {"role": "sub_agent", "json": "subagent.json"}
#     ]
#
# ``subagent.json`` is looked up in the directory holding the JSON file that
# declares the link, then in each of its parent directories up to the
# filesystem root (``subagent.json`` next to the declaring file always wins).
# Only the referenced file's root-level fields are registered, as exactly one
# sub-provider entry. Expansion is deliberately NOT recursive: when the linked
# file declares its own ``sub_provider`` / ``sub_providers`` (or a nested
# ``json`` link), those are ignored -- a linked config contributes its own
# provider only, never a chain of providers.
# Extra keys on the link entry (everything but ``json``/``role``) override the
# linked file's root fields; ``role`` overrides the linked file's ``role``.


def _read_json_file(path: Path) -> dict[str, Any]:
    """Read *path* and return its JSON object payload (empty dict on failure)."""
    from kimix.ui.printing import print_warning

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = orjson.loads(f.read())
    except orjson.JSONDecodeError as e:
        print_warning(f"Invalid JSON in config file: {str(path)} ({e})")
        return {}
    except Exception as e:
        print_warning(f"Failed to load config file: {str(path)} ({e})")
        return {}
    if not isinstance(data, dict):
        print_warning(f"Config file must contain a JSON object: {str(path)}")
        return {}
    return data


def _resolve_linked_config(name: str, origin_dir: Path) -> Path | None:
    """Locate linked config *name* starting at *origin_dir*, walking up to root.

    Absolute paths are used as-is. Returns the resolved file path, or ``None``
    when the file exists in no ancestor directory of *origin_dir*.
    """
    candidate = Path(name)
    if candidate.is_absolute():
        return candidate.resolve() if candidate.is_file() else None

    try:
        origin_dir = origin_dir.resolve()
    except OSError:
        pass
    for directory in (origin_dir, *origin_dir.parents):
        found = directory / name
        if found.is_file():
            return found.resolve()
    return None


def _expand_sub_provider_links(entries: list[Any], origin_dir: Path) -> list[Any]:
    """Return *entries* with every ``{"json": ...}`` link replaced by its config.

    Non-link entries are passed through untouched so inline sub-providers keep
    working. Each link yields exactly one entry built from the linked config's
    root fields; expansion never recurses, so a linked config's own
    ``sub_provider`` / ``sub_providers`` are ignored.
    """
    from kimix.ui.printing import print_debug, print_warning

    expanded: list[Any] = []
    for entry in entries:
        if not isinstance(entry, dict) or _SUB_PROVIDER_LINK_KEY not in entry:
            expanded.append(entry)
            continue

        target = entry.get(_SUB_PROVIDER_LINK_KEY)
        if not isinstance(target, str) or not target.strip():
            print_warning(
                f"Ignoring sub_provider link with invalid "
                f"'{_SUB_PROVIDER_LINK_KEY}' value: {target!r}"
            )
            continue

        resolved = _resolve_linked_config(target, origin_dir)
        if resolved is None:
            print_warning(
                f"Sub_provider config file not found: {target} "
                f"(searched upward from {str(origin_dir)})"
            )
            continue

        linked = _read_json_file(resolved)
        if not linked:
            continue

        print_debug(f"Sub_provider config link resolved: {target} -> {str(resolved)}")
        expanded.append(_linked_config_to_entry(linked, entry, resolved))
    return expanded


def _has_multiple_api_keys(entry: dict[str, Any]) -> bool:
    """Whether *entry* declares more than one api key (i.e. can rotate)."""
    from kimix.utils.api_keys import api_key_count

    return api_key_count(entry) > 1


def _linked_config_to_entry(
    linked: dict[str, Any],
    link_entry: dict[str, Any],
    origin: Path | None = None,
    *,
    mark_source: bool = False,
) -> dict[str, Any]:
    """Turn a linked JSON config into the single sub-provider entry it declares.

    The linked file's root-level fields become the entry; its own
    ``sub_provider`` / ``sub_providers`` (and any nested ``json`` link) are
    dropped, because links do not recurse. Keys on *link_entry* other than
    ``json`` / ``role`` override the linked root fields, and ``role`` on the
    link entry overrides the linked file's role.

    With ``mark_source=True`` the entry is tagged as an api-key *root* provider
    of *origin* (a ``sub_providers`` link never is — see
    :func:`_mark_root_provider_source`); a CLI ``--<role>=x.json`` override is
    the one case where the linked file's own ``_cached_index`` belongs to it.
    """
    from kimix.ui.printing import print_debug

    from kimix.utils.api_keys import BOOKKEEPING_KEYS, SOURCE_PATH_KEY

    ignored = [key for key in ("sub_provider", "sub_providers") if linked.get(key)]
    if ignored:
        print_debug(
            f"Ignoring nested {' / '.join(ignored)} declared in linked sub_provider "
            f"config {str(origin) if origin is not None else '<linked config>'}: "
            f"sub_provider json links are not recursive"
        )

    entry = {
        key: value
        for key, value in linked.items()
        if key not in _LINKED_CONFIG_DROP_KEYS and key not in BOOKKEEPING_KEYS
    }
    for key, value in link_entry.items():
        if key not in (_SUB_PROVIDER_LINK_KEY, "role"):
            entry[key] = value
    role = link_entry.get("role")
    if role:
        entry["role"] = role
    if mark_source:
        _mark_root_provider_source(entry, origin)
    elif origin is not None and _has_multiple_api_keys(entry):
        # A ``sub_providers`` link contributes a provider whose api_key *array*
        # lives in *origin*, not in the declaring file.  Record that origin so
        # ``_pick_main_from_sub_providers`` can attribute a promoted entry to the
        # file its keys came from instead of the root's.
        #
        # Only multi-key providers are tagged: a single-key linked entry keeps the
        # documented shape "exactly the linked file's root fields", and it has no
        # rotation index to persist anyway.
        entry[SOURCE_PATH_KEY] = str(origin)
    return entry


def _expand_config_sub_provider_links(config_data: dict[str, Any], origin_dir: Path) -> None:
    """Rewrite ``sub_provider``/``sub_providers`` in *config_data* in place.

    Every ``{"json": ...}`` entry is replaced by the entries of the referenced
    config file (see :func:`_expand_sub_provider_links`), so downstream
    normalization only ever sees fully materialized provider dicts.
    """
    for key in ("sub_provider", "sub_providers"):
        src = config_data.get(key)
        if isinstance(src, dict):
            entries: list[Any] = [src]
        elif isinstance(src, list):
            entries = src
        else:
            continue
        config_data[key] = _expand_sub_provider_links(entries, origin_dir)


# ── Config file loading ────────────────────────────────────────────────────


def _resolve_config_file(config_path: Path) -> Path | None:
    """Search for a JSON config file, returning its resolved path or ``None``.

    Searches in order:
      1. Direct path (``config_path`` itself)
      2. Parent directories of CWD
      3. Parent directories of this file (``config.py``)
      4. ``PATH`` environment variable directories
    """
    path = config_path

    if path.exists() and path.is_file():
        return path.resolve()

    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        candidate = parent / path.name
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    file_dir = Path(__file__).resolve().parent
    for parent in [file_dir, *file_dir.parents]:
        candidate = parent / path.name
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        path_dir = path_dir.strip()
        if not path_dir:
            continue
        candidate = Path(path_dir) / path.name
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    return None


def _load_config_file(config_path: Path) -> dict[str, Any]:
    """Search for and load a JSON config file (see :func:`_resolve_config_file`)."""
    from kimix.ui.printing import print_error

    path = _resolve_config_file(config_path)
    if path is None:
        print_error(f"Config file not found: {str(config_path)}")
        sys.exit(1)

    return _read_json_file(path)


# ── .kimix/config.json loading ─────────────────────────────────────────────

# Cache of parsed ``.kimix/config.json`` contents, keyed by resolved path, so
# the file is read and parsed with orjson at most once per path per process.
_config_json_cache: dict[Path, dict[str, Any]] = {}


def load_config_json(work_dir: str | Path | None = None) -> dict[str, Any]:
    """Load and parse ``<work_dir>/.kimix/config.json`` with orjson (once per path).

    The parsed dict is cached by resolved path, so repeated calls never touch
    the filesystem or re-parse the JSON. Missing files, invalid JSON and
    non-object payloads all yield an empty dict.

    Args:
        work_dir: Directory containing ``.kimix/config.json``. Defaults to CWD.

    Returns:
        The parsed config dict (possibly empty). The cached instance is
        returned directly; callers must not mutate it.
    """
    root = Path(work_dir) if work_dir is not None else Path.cwd()
    config_path = (root / ".kimix" / "config.json").resolve()
    cached = _config_json_cache.get(config_path)
    if cached is not None:
        return cached

    config_json: dict[str, Any] = {}
    try:
        raw = config_path.read_bytes()
        loaded = orjson.loads(raw)
        if isinstance(loaded, dict):
            config_json = loaded
    except (OSError, orjson.JSONDecodeError, ValueError):
        pass
    _config_json_cache[config_path] = config_json
    return config_json


def clear_config_json_cache() -> None:
    """Drop all cached ``.kimix/config.json`` payloads (useful after edits/tests)."""
    _config_json_cache.clear()


# ── Skill directory auto-loading ───────────────────────────────────────────


def _collect_skill_dirs(
    skill_dir_cfg: Any,
    cwd: Path,
) -> list["KaosPath"]:
    """Resolve a ``skill_dir`` config value (str or list) into existing dirs."""
    from kimix.ui.printing import print_debug, print_warning
    from kaos.path import KaosPath

    if isinstance(skill_dir_cfg, str):
        skill_dir_cfg = [skill_dir_cfg]
    if not isinstance(skill_dir_cfg, list):
        return []

    resolved: list[KaosPath] = []
    for sd in skill_dir_cfg:
        if not isinstance(sd, str):
            continue
        sd_path = Path(sd)
        if not sd_path.is_absolute():
            sd_path = cwd / sd_path
        sd_path = sd_path.resolve()
        if sd_path.exists() and sd_path.is_dir():
            resolved.append(KaosPath(str(sd_path)))
            print_debug(f"Skill dir from config: {str(sd_path)}")
        else:
            print_warning(f"Skill dir from config not found: {str(sd_path)}")
    return resolved


def _load_skill_dirs() -> None:
    """Auto-load skill directories from config files in CWD.

    Skill dirs are sought in both ``.kimix/config.json`` (the current setting,
    parsed once via :func:`load_config_json`) and the deprecated
    ``.kimix/skill.json``. If ``skill.json`` exists, a deprecation warning is
    logged for the user.
    """
    from kimix.ui.printing import print_debug, print_warning

    cwd = Path.cwd()
    skill_dirs_from_cfg: list[Any] = []

    # 1. Current setting: skill_dir inside .kimix/config.json
    config_json = load_config_json(cwd)
    skill_dirs_from_cfg.extend(_collect_skill_dirs(config_json.get("skill_dir"), cwd))

    # 2. Deprecated setting: .kimix/skill.json
    skill_json_path = cwd / ".kimix" / "skill.json"
    if skill_json_path.exists():
        print_warning(
            ".kimix/skill.json is deprecated; move its 'skill_dir' setting "
            "into .kimix/config.json instead."
        )
        try:
            skill_json = orjson.loads(skill_json_path.read_text(encoding="utf-8"))
            if isinstance(skill_json, dict):
                print_debug(".kimix/skill.json exists.")
                skill_dirs_from_cfg.extend(
                    _collect_skill_dirs(skill_json.get("skill_dir"), cwd)
                )
        except Exception as e:
            print_warning(f"Failed to read skill_dir from .kimix/skill.json: {e}")

    if skill_dirs_from_cfg:
        existing = list(base._default_skill_dirs)
        seen = {str(p) for p in existing}
        for sd in skill_dirs_from_cfg:
            if str(sd) not in seen:
                seen.add(str(sd))
                existing.append(sd)
        base.set_default_skill_dirs(existing)


# ── Load provider config dict (used by init and by default_config path) ─────


def _load_and_set_provider(
    config_data: dict[str, Any],
    config_path: str | Path | None = None,
) -> None:
    """Extract sub_provider info, normalize, and set on base globals.

    ``config_path`` is the JSON file ``config_data`` came from, when known. It
    anchors relative ``{"json": ...}`` sub-provider links and their upward
    search (see :func:`_expand_config_sub_provider_links`); when unknown -- e.g.
    inline ``config_json`` -- the current working directory is used.

    Mutates ``config_data`` in place (expands and pops
    ``sub_provider``/``sub_providers``).
    """
    from kimix.ui.printing import print_debug

    if config_path is not None:
        resolved_config_path = Path(config_path).resolve()
        origin_dir = resolved_config_path.parent
        print_debug(f"Config dir: {origin_dir} ({resolved_config_path.name})")
    else:
        resolved_config_path = None
        origin_dir = Path.cwd()
    _expand_config_sub_provider_links(config_data, origin_dir)

    sub_provider = config_data.pop("sub_provider", None)
    sub_providers = config_data.pop("sub_providers", None)
    _inherit_sub_provider_defaults(config_data, sub_provider, sub_providers)
    normalized_providers = _normalize_sub_providers(sub_provider, sub_providers)
    _pick_main_from_sub_providers(config_data, sub_provider, sub_providers)
    _mark_root_provider_source(config_data, resolved_config_path)
    base.set_default_provider(config_data)
    print_debug(f"Provider model: {config_data.get('model', 'None')}")
    # Always replace the sub-provider list so a config without sub-providers
    # never inherits stale entries from a previously loaded config.
    base.set_default_sub_providers(normalized_providers)
    if normalized_providers:
        roles = [p.get("role", "sub_agent") for p in normalized_providers]
        print_debug(f"Sub-provider roles loaded: {', '.join(roles)}")


# ── CLI role-specific sub-provider overrides ───────────────────────────────


def _mark_root_provider_source(
    config_data: dict[str, Any],
    config_path: Path | None,
) -> None:
    """Tag ``config_data`` with the JSON file it came from (api-key rotation).

    ``kimix.utils.api_keys.persist_cached_index`` writes ``_cached_index`` back
    into that exact file, so the next process starts on the account that last
    worked.  Only the *root* provider is tagged: an inline ``sub_providers``
    entry shares the same file, and persisting its index would overwrite the
    root's.  An in-memory ``--config-json`` provider stays untagged and rotates
    in memory only.
    """
    from kimix.utils.api_keys import SOURCE_PATH_KEY, SOURCE_ROOT_KEY

    # An entry that already carries the file its ``api_key`` array came from keeps
    # it: a sub-provider promoted to main provider (``_pick_main_from_sub_providers``)
    # or a ``{"json": ...}`` link must persist its index into *that* file, not into
    # the root file that merely declared the link.
    if config_path is None:
        # In-memory provider (``--config-json``): rotates in memory only.
        config_data.pop(SOURCE_PATH_KEY, None)
        config_data.pop(SOURCE_ROOT_KEY, None)
        config_data.pop("_promoted_inline", None)
        return
    if config_data.pop("_promoted_inline", False):
        # Keys came from an inline entry in this very file: the file's
        # ``_cached_index`` would be shadowed on reload, so do not pretend to
        # persist one.
        config_data.pop(SOURCE_PATH_KEY, None)
        config_data.pop(SOURCE_ROOT_KEY, None)
        return
    own_origin = config_data.get(SOURCE_PATH_KEY)
    if isinstance(own_origin, str) and own_origin.strip():
        config_data[SOURCE_ROOT_KEY] = True
        return
    config_data[SOURCE_PATH_KEY] = str(config_path)
    config_data[SOURCE_ROOT_KEY] = True


def _load_cli_sub_provider(role: str, config_path: str | Path) -> dict[str, Any] | None:
    """Load one CLI ``--<role>=<path.json>`` override as a sub-provider entry.

    Follows the ``{"role": role, "json": path}`` sub-provider link design: the
    referenced file contributes only its root-level provider fields (nested
    ``sub_provider`` / ``sub_providers`` are ignored), its ``role`` is forced to
    *role*, and missing keys are inherited from the main provider.

    The path itself is resolved with :func:`_resolve_config_file` (the same
    lookup order as ``--config``). Returns the normalized entry, or ``None``
    when the file is unreadable or fails sub-provider validation.
    """
    from kimix.ui.printing import print_debug, print_error

    resolved = _resolve_config_file(Path(config_path))
    if resolved is None:
        print_error(f"Config file not found: {str(config_path)}")
        sys.exit(1)

    linked = _read_json_file(resolved)
    if not linked:
        return None

    print_debug(f"CLI --{role} config resolved: {str(config_path)} -> {str(resolved)}")
    entry = _linked_config_to_entry(linked, {"role": role}, resolved, mark_source=True)
    _inherit_sub_provider_defaults(base._default_provider or {}, entry, None)
    normalized = _normalize_sub_providers(entry, None)
    return normalized[0] if normalized else None


def _apply_cli_sub_provider_overrides(
    overrides: dict[str, str | Path | None],
) -> None:
    """Register CLI ``--sub_agent`` / ``--planner`` / ``--researcher`` overrides.

    Priority: CLI flags > ``sub_provider`` / ``sub_providers`` in ``--config``.
    Each valid override removes every existing entry with the same role (from
    either ``sub_provider`` or ``sub_providers``) and puts the CLI entry first,
    leaving all other roles -- including every ``backup`` entry -- untouched.
    """
    from kimix.ui.printing import print_debug

    for role in CLI_SUB_PROVIDER_ROLES:
        config_path = overrides.get(role)
        if config_path is None or not str(config_path).strip():
            continue
        entry = _load_cli_sub_provider(role, config_path)
        if entry is None:
            continue
        remaining = [
            p for p in base._default_sub_providers
            if p.get("role", "sub_agent") != role
        ]
        base.set_default_sub_providers([entry, *remaining])
        print_debug(f"Sub-provider role '{role}' set from CLI: {entry.get('model', 'None')}")


# ── Public init() ──────────────────────────────────────────────────────────


def init(
    config_path: str | Path | None = None,
    config_json: str | None = None,
    *,
    yolo: bool = True,
    think: bool = True,
    skill_dir: list[str] | None = None,
    manually_cot: bool = False,
    colorful_print: bool = True,
    clean: bool = False,
    sub_agent: str | Path | None = None,
    planner: str | Path | None = None,
    researcher: str | Path | None = None,
    token_budget: int | None = None,
) -> None:
    """Initialize kimix global state. Must be called before ``prompt()`` in non-CLI scripts.

    Args:
        config_path: Path to a JSON config file (provider settings).
        config_json: JSON string with provider settings (alternative to config_path).
        yolo: Enable YOLO mode (auto-approve tool calls).
        think: Enable thinking mode.
        skill_dir: Additional skill directories to load.
        manually_cot: Enable manually CoT mode.
        colorful_print: Enable ANSI-colorful output.
        clean: Delete session cache after quit.
        sub_agent: JSON config path for the ``sub_agent`` role (overrides ``sub_provider``/``sub_providers``).
        planner: JSON config path for the ``planner`` role (overrides ``sub_provider``/``sub_providers``).
        researcher: JSON config path for the ``researcher`` role (overrides ``sub_provider``/``sub_providers``).
    """
    # Lazy imports to avoid circular dependencies:
    #   session.py imports _create_config from this module,
    #   so we import session internals only when an existing session must be closed.
    from kimix.cli_impl import constants
    from kimix.ui.printing import print_debug, print_error, print_warning
    from kaos.path import KaosPath

    # 1. Dispose existing default session (if any)
    if _globals._default_session is not None:
        from kimix.utils.session import close_session

        sess = _globals._default_session
        _globals._default_session = None
        close_session(sess)

    # 2. Reset / set base globals
    base._colorful_print = colorful_print
    import kimix.ui.printing as _printing

    _printing._colorful_print = colorful_print
    base.set_default_thinking(think)
    base.set_default_yolo(yolo)
    base.set_default_manually_cot(manually_cot)
    base.set_default_budget_limits(token_budget)

    # 3. Clean mode
    constants.CLEAN_MODE = clean
    if clean:
        print_debug("Clean mode ON, delete cache file after quit.")

    # 4. Skill directories
    # Reset to auto-detected defaults (empty first, then auto-load)
    base._default_skill_dirs = []

    # Auto-load from .kimix/config.json (and deprecated .kimix/skill.json)
    _load_skill_dirs()

    # Add explicit skill dirs
    if skill_dir:
        existing = list(base._default_skill_dirs)
        for sd in skill_dir:
            sd_path = Path(sd)
            if not sd_path.is_absolute():
                sd_path = Path.cwd() / sd_path
            sd_path = sd_path.resolve()
            if sd_path.exists() and sd_path.is_dir():
                existing.append(KaosPath(str(sd_path)))
                print_debug(f"Skill dir added: {str(sd_path)}")
            else:
                print_warning(f"Skill dir not found: {str(sd_path)}")
        base.set_default_skill_dirs(existing)

    # 5. Load provider config
    if config_path is not None:
        resolved_config = _resolve_config_file(Path(config_path))
        if resolved_config is None:
            print_error(f"Config file not found: {str(config_path)}")
            sys.exit(1)
        config_data = _read_json_file(resolved_config)
        if config_data:
            # Anchor relative `{"json": ...}` sub-provider links on this file.
            _load_and_set_provider(config_data, resolved_config)
    elif config_json is not None:
        try:
            config_data = orjson.loads(config_json)
            if not isinstance(config_data, dict):
                raise ValueError("config_json must parse to a JSON object")
            # No backing file: resolve sub-provider links from the CWD upward.
            _load_and_set_provider(config_data, None)
        except orjson.JSONDecodeError as e:
            print_error(f"Invalid config JSON: {e}")
            sys.exit(1)
        except ValueError as e:
            print_error(str(e))
            sys.exit(1)
    else:
        # Fallback to default_config.json
        default_config_path = Path(__file__).parent.parent / "default_config.json"
        if default_config_path.exists():
            config_data = _read_json_file(default_config_path)
            if config_data:
                _load_and_set_provider(config_data, default_config_path)

    # 6. CLI role-specific sub-provider overrides (--sub_agent / --planner / --researcher)
    _apply_cli_sub_provider_overrides(
        {"sub_agent": sub_agent, "planner": planner, "researcher": researcher}
    )


# ── Generic config construction from a provider dict ───────────────────────


# ── Middle-end frontend tolerances ──────────────────────────────

_LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
_LOOPBACK_PORT_WARNED: set[tuple[str]] = set()

_MIDDLE_PROBE_TIMEOUT_S = 1.5
_MIDDLE_FALLBACK_CONTEXT_SIZE = 128000
_MIDDLE_FALLBACK_MAX_TOKENS = 32000
_MIDDLE_MODELS_CACHE: dict[tuple[str, str], tuple[int, int] | None] = {}
_MIDDLE_PROBE_WARNED: set[tuple[str, str]] = set()
_MIDDLE_PROBE_HEADER_WARNED: set[tuple[str, str]] = set()


def clear_middle_model_probe_cache() -> None:
    """Test hook: clear the in-process /models probe cache and warning sets."""
    _MIDDLE_MODELS_CACHE.clear()
    _MIDDLE_PROBE_WARNED.clear()
    _MIDDLE_PROBE_HEADER_WARNED.clear()
    _LOOPBACK_PORT_WARNED.clear()


def _is_loopback_hostname(host: str | None) -> bool:
    if not host:
        return False
    return host.strip().lower().strip("[]") in _LOOPBACK_HOSTNAMES


def _is_loopback_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        from urllib.parse import urlsplit

        parsed = urlsplit(str(url))
    except ValueError:
        return False
    return _is_loopback_hostname(parsed.hostname)


def _compose_base_url(provider_dict: dict[str, Any]) -> str | None:
    """Synthesize ``LLMProvider.base_url`` from ``url``/``base_url`` + ``port``.

    Implements the port/allocation rules: an explicit ``port`` fills a missing URL port,
    a matching URL port is accepted unchanged, and a conflicting URL port
    raises ``ValueError`` (caller prints a clean error and exits).
    """
    from urllib.parse import urlsplit, urlunsplit

    raw_url = provider_dict.get("base_url") or provider_dict.get("url")
    if not raw_url:
        return None
    if not isinstance(raw_url, str):
        raw_url = str(raw_url)

    port = provider_dict.get("port")
    if port is None:
        try:
            parsed = urlsplit(raw_url)
        except ValueError:
            return raw_url
        try:
            parsed_port = parsed.port
        except ValueError:
            parsed_port = None
        if (
            parsed.scheme in ("http", "https")
            and _is_loopback_url(raw_url)
            and parsed_port is None
        ):
            key = (raw_url,)
            if key not in _LOOPBACK_PORT_WARNED:
                _LOOPBACK_PORT_WARNED.add(key)
                from kimix.ui.printing import print_warning

                print_warning(
                    f"loopback URL '{raw_url}' has no explicit port and will use the "
                    "default port 80/443; kimix middle listens on port 4098 by default — "
                    'add "port": 4098 to your provider config.'
                )
        return raw_url

    if isinstance(port, bool):
        raise ValueError(f"invalid port {port!r}: must be an integer in 1..65535")
    if isinstance(port, int):
        numeric_port = port
    elif isinstance(port, str):
        try:
            numeric_port = int(port.strip())
        except ValueError as exc:
            raise ValueError(
                f"invalid port {port!r}: must be an integer in 1..65535"
            ) from exc
    else:
        raise ValueError(f"invalid port {port!r}: must be an integer in 1..65535")
    if not 1 <= numeric_port <= 65535:
        raise ValueError(f"invalid port {port!r}: must be an integer in 1..65535")

    try:
        parsed = urlsplit(raw_url)
    except ValueError as exc:
        raise ValueError(f"invalid url {raw_url!r}: {exc}") from exc
    try:
        existing_port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid port in url {raw_url!r}") from exc

    if existing_port is not None:
        if existing_port == numeric_port:
            return raw_url
        raise ValueError(
            f'port mismatch for {raw_url}: url uses {existing_port} but "port" is {numeric_port}'
        )

    hostname = parsed.hostname
    if not parsed.scheme or not hostname:
        raise ValueError(f"invalid url {raw_url!r} for port synthesis")
    host_part = f"[{hostname}]" if ":" in hostname and not hostname.startswith("[") else hostname
    userinfo = ""
    if "@" in parsed.netloc:
        userinfo = parsed.netloc.rsplit("@", 1)[0] + "@"
    new_netloc = f"{userinfo}{host_part}:{numeric_port}"
    return urlunsplit((parsed.scheme, new_netloc, parsed.path, parsed.query, parsed.fragment))


def _raw_key_candidate(provider_dict: dict[str, Any]) -> str | None:
    api_key = provider_dict.get("api_key")
    if isinstance(api_key, str) and api_key.strip():
        return api_key
    if isinstance(api_key, (list, tuple)):
        for item in api_key:
            if isinstance(item, str) and item.strip():
                return item
    candidate = os.environ.get("KIMI_API_KEY") or os.environ.get("KIMIX_API_KEY")
    return candidate if candidate else None


def _warn_probe_fallback_once(base_url: str, model_name: str) -> None:
    key = (base_url.rstrip("/"), model_name)
    if key in _MIDDLE_PROBE_WARNED:
        return
    _MIDDLE_PROBE_WARNED.add(key)
    from kimix.ui.printing import print_warning
    from urllib.parse import urlsplit

    try:
        parsed = urlsplit(base_url)
        host_port = parsed.netloc or base_url
    except ValueError:
        host_port = base_url
    print_warning(
        f"Could not determine max_context_size for model '{model_name}' from "
        f"{base_url.rstrip('/')}/models; using conservative defaults "
        f"{_MIDDLE_FALLBACK_CONTEXT_SIZE} / {_MIDDLE_FALLBACK_MAX_TOKENS}. "
        f'Is "kimix --middle" running on {host_port}? '
        "(plain http://127.0.0.1 without a port hits port 80)"
    )


def _probe_middle_models(
    base_url: str, model_name: str, api_key: str | None
) -> tuple[int, int] | None:
    """Probe ``GET {base_url}/models`` for the requested model's window.

    Results (including failures) are cached per ``(base_url, model)`` so a
    down middle costs at most one 1.5 s stall per process.
    """
    if not base_url or not model_name:
        return None
    key = (base_url.rstrip("/"), model_name)
    if key in _MIDDLE_MODELS_CACHE:
        return _MIDDLE_MODELS_CACHE[key]

    cache_value: tuple[int, int] | None = None
    try:
        import httpx
        from urllib.parse import urlsplit

        url = base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        with httpx.Client(timeout=_MIDDLE_PROBE_TIMEOUT_S, follow_redirects=False) as client:
            response = client.get(url, headers=headers)
            if 200 <= response.status_code < 300:
                header_present = response.headers.get("x-kimix-middle") is not None
                if not header_present:
                    if key not in _MIDDLE_PROBE_HEADER_WARNED:
                        _MIDDLE_PROBE_HEADER_WARNED.add(key)
                        from kimix.ui.printing import print_warning

                        print_warning(
                            f"endpoint {base_url} did not identify as kimix middle "
                            "(missing X-Kimix-Middle header)."
                        )
                else:
                    try:
                        parsed_base = urlsplit(base_url)
                        root = f"{parsed_base.scheme}://{parsed_base.netloc}"
                        version_response = client.get(root + "/middle/version", headers=headers)
                        if 200 <= version_response.status_code < 300:
                            version_data = orjson.loads(version_response.content)
                            peer_port = (
                                version_data.get("port")
                                if isinstance(version_data, dict)
                                else None
                            )
                            try:
                                configured_port = parsed_base.port
                            except ValueError:
                                configured_port = None
                            if (
                                isinstance(peer_port, int)
                                and not isinstance(peer_port, bool)
                                and configured_port is not None
                                and peer_port != configured_port
                            ):
                                from kimix.ui.printing import print_debug

                                print_debug(
                                    f"kimix middle /middle/version reports port {peer_port} "
                                    f"but base_url uses port {configured_port}"
                                )
                    except Exception:
                        pass
                data = orjson.loads(response.content)
                entries = data.get("data") if isinstance(data, dict) else None
                if isinstance(entries, list):
                    for entry in entries:
                        if not isinstance(entry, dict) or entry.get("id") != model_name:
                            continue
                        ctx = entry.get("context_length")
                        out = entry.get("max_output_tokens")
                        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx > 0:
                            if not (
                                isinstance(out, int)
                                and not isinstance(out, bool)
                                and out > 0
                            ):
                                out = ctx // 4
                            cache_value = (ctx, out)
                        break
    except Exception:
        cache_value = None

    _MIDDLE_MODELS_CACHE[key] = cache_value
    return cache_value


def _resolve_api_key(provider_dict: dict[str, Any]) -> str:
    """Resolve the API key from the provider dict or environment variables.

    ``api_key`` may be a single string (historic shape) or an **array** of keys,
    one per account.  For an array the active element is
    ``_cached_index % len(api_key)`` (see :mod:`kimix.utils.api_keys`), so a
    rotation performed by the retry layer is picked up here on the next LLM
    build without any further plumbing.
    """
    from kimix.utils.api_keys import active_api_key

    api_keys = active_api_key(provider_dict)
    api_key = api_keys
    if not api_key:
        api_key = os.environ.get("KIMI_API_KEY")
    if not api_key:
        api_key = os.environ.get("KIMIX_API_KEY")
    if not api_key:
        base_url = provider_dict.get("base_url") or provider_dict.get("url")
        if _is_loopback_url(base_url):
            from kimix.ui.printing import print_debug

            print_debug("api_key missing for local endpoint; using placeholder 'local'")
            return "local"
        from kimix.ui.printing import print_warning

        print_warning(
            "api_key not found. May config in JSON, or set to env `KIMI_API_KEY` or `KIMIX_API_KEY`"
        )
        api_key = ""
    return api_key


def _build_llm_model(provider_dict: dict[str, Any]) -> "LLMModel":
    """Build ``LLMModel`` generically from provider_dict keys.

    Any key that is a declared field of ``LLMModel`` is extracted from
    ``provider_dict`` and passed to the constructor.
    """
    from kimi_cli.config import LLMModel, _resolve_model_defaults

    model_data = {key: provider_dict[key] for key in LLMModel.model_fields if key in provider_dict}
    model_name = model_data.get("model") or ""
    if model_data.get("max_context_size") is None:
        resolved = _resolve_model_defaults(model_name) if model_name else None
        if resolved is not None:
            # Known model name: let LLMModel._derive_defaults fill the values.
            pass
        else:
            try:
                base_url = _compose_base_url(provider_dict)
            except ValueError as exc:
                from kimix.ui.printing import print_error

                print_error(str(exc))
                sys.exit(1)
            if _is_loopback_url(base_url) and base_url:
                info = _probe_middle_models(
                    base_url, model_name, _raw_key_candidate(provider_dict)
                )
                if info is not None:
                    model_data["max_context_size"] = info[0]
                    if model_data.get("max_tokens") is None:
                        model_data["max_tokens"] = info[1]
                else:
                    model_data["max_context_size"] = _MIDDLE_FALLBACK_CONTEXT_SIZE
                    if model_data.get("max_tokens") is None:
                        model_data["max_tokens"] = _MIDDLE_FALLBACK_MAX_TOKENS
                    _warn_probe_fallback_once(base_url, model_name)
            # Non-loopback unknown model: leave max_context_size unset so the
            # LLMModel validator reports the error and exits (existing behavior).
    if "max_context_size" in model_data and model_data["max_context_size"] is not None:
        model_data["max_context_size"] = int(model_data["max_context_size"])
    if model_data.get("max_tokens") is not None:
        model_data["max_tokens"] = int(model_data["max_tokens"])
    return LLMModel(**model_data)


def _build_llm_provider(provider_dict: dict[str, Any]) -> "LLMProvider":
    """Build ``LLMProvider`` generically from provider_dict keys.

    Any key that is a declared field of ``LLMProvider`` is extracted from
    ``provider_dict``. Special handling applies to ``base_url``/``url``,
    ``api_key``, ``oauth`` and ``openai_settings``.
    """
    from kimi_cli.config import LLMProvider

    try:
        composed_base_url = _compose_base_url(provider_dict)
    except ValueError as exc:
        from kimix.ui.printing import print_error

        print_error(str(exc))
        sys.exit(1)

    provider_data: dict[str, Any] = {}
    for key in LLMProvider.model_fields:
        if key == "base_url":
            provider_data[key] = composed_base_url
        elif key == "api_key":
            provider_data[key] = SecretStr(_resolve_api_key(provider_dict))
        elif key == "oauth":
            oauth_dict = provider_dict.get("oauth")
            if isinstance(oauth_dict, dict):
                provider_data[key] = OAuthRef(**oauth_dict)
        elif key == "openai_settings":
            settings_dict = provider_dict.get("openai_settings")
            if isinstance(settings_dict, dict):
                provider_data[key] = OpenAISettings(**settings_dict)
        elif key in provider_dict:
            provider_data[key] = provider_dict[key]
    return LLMProvider(**provider_data)


def _get_config_recognized_keys() -> set[str]:
    """Return the set of provider_dict keys that are recognized by ``Config``.

    This is derived directly from the declared fields of ``Config``,
    ``LLMModel`` and ``LLMProvider``, plus legacy/alias keys.
    """
    from kimi_cli.config import LLMModel, LLMProvider

    return (
        set(Config.model_fields.keys())
        | set(LLMModel.model_fields.keys())
        | set(LLMProvider.model_fields.keys())
        | {
            "url",
            "model_name",
            "name",
            "role",
            # Multi-account bookkeeping (see kimix.utils.api_keys): the array
            # shape of ``api_key`` plus the persisted active-index marker.
            "_cached_index",
            "_source_path",
            "_source_root",
            "port",
            # Legacy alias for ``custom_provider_feature: "opencode"``.
            "opencode",
        }
    )


# ── Non-interactive (worker) cost defaults ────────────────────────────────
# A non-interactive run is one task with no human to cut it short. On a large
# (e.g. 1M-token) context window, window-ratio triggers alone (70% prune / 80%
# compaction = 700K/800K tokens) never fire within a normal benchmark task, so
# every old ThinkPart and tool dump is replayed verbatim on every request and
# prompt cost grows quadratically with steps (kimix-defection.md D-1/D-2/D-4).
# Worker defaults therefore bound replay and fixed prompt overhead without
# causing premature compaction or destructive re-read thrashing:
#   * ``prune_soft_token_threshold = 8_000`` (message tokens, ~12K wire tokens
#     with system prompt + tool schemas): soft pruning fires early on large
#     windows to elide aged bulky ``ThinkPart`` blocks (keeping the latest
#     ``prune_think_recent_protected = 1`` assistant turn verbatim and ignoring
#     tiny snippets < ``prune_think_min_chars = 1_200`` chars) plus strictly
#     safe Pass-1 redundant tool outputs (superseded reads/tests, near-dups);
#   * ``prune_soft_oversized_token_threshold = 64_000`` +
#     ``prune_tool_output_min_tokens = 4_096``: Pass-2 ``oversized_output`` /
#     ``resolved_error`` elision only runs when pruned message history still
#     exceeds 64K tokens and only touches >=4K-token (~16KB) dumps, preventing
#     unique 2KB–15KB source file reads from being wiped and re-read in loops;
#   * ``compaction_soft_token_threshold = 120_000``: auto-compaction stays
#     armed as a true safety ceiling on 1M windows without firing prematurely
#     at 50K on single-turn coding tasks (where compaction destroys KV cache
#     and triggers post-compaction re-work);
#   * ``tool_output_max_bytes = 32_768``: cap a single inline tool result at
#     32 KiB (folded head/tail preview + archive pointer, never verbatim above
#     32 KiB, including 50 KiB ``self_bounded`` read/grep/shell outputs);
#   * ``deferred_catalog_extensions_only = True``: omit the system-prompt
#     ``<deferred-tools-catalog>`` block when only builtin second-class tools
#     are deferred (their names still appear in ``tool_search``'s description,
#     and full schemas never leak before ``tool_search``), while still
#     rendering the catalog when MCP/plugin extension schemas are deferred;
#   * ``skill_catalog_include_builtin = False``: omit builtin-scoped skills
#     from the worker system prompt ``Skills:`` block (project/user/extra
#     skills remain listed), cutting fixed per-request prompt overhead;
#   * ``convergence_gate_enabled = True``: advisory-only convergence nudges —
#     repeating an already-clean verification with no file edit in between
#     appends a wrap-up directive to the tool result (it never ends a turn on
#     the tool-calling step itself);
#   * no background async compaction at turn end (a one-shot run gets `/exit`
#     right after the answer, so the turn-end compaction request was sent 17
#     times and never answered);
#   * NEVER cut a running session short: the task token budget stays unlimited
#     (``None``) and the hard stop stays advisory.  While the remote provider
#     answers normally the model itself decides when the task is done — a
#     budget hard stop truncated T30/T02 mid-repair and ended sessions the
#     model had not finished.  An operator who wants a limit pins
#     ``loop_control.task_token_budget`` (and ``budget_hard_stop_enabled``)
#     explicitly in the config; the soft warning / wrap-up directives still
#     fire for that explicit budget.
# Any explicit value in the config's ``loop_control`` block (including 0/False)
# wins.
_WORKER_PRUNE_SOFT_TOKEN_THRESHOLD = 8_000
_WORKER_PRUNE_SOFT_OVERSIZED_TOKEN_THRESHOLD = 64_000
_WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD = 120_000
_WORKER_PRUNE_STABLE_PREFIX_MESSAGES = 1
_WORKER_PRUNE_RECENT_MESSAGES_PROTECTED = 4
_WORKER_PRUNE_THINK_RECENT_PROTECTED = 1
_WORKER_PRUNE_THINK_MIN_CHARS = 1_200
_WORKER_PRUNE_TOOL_OUTPUT_MIN_TOKENS = 4_096
_WORKER_PRUNE_COOLDOWN_STEPS = 2
#: Legacy reference value kept for documentation/tests only — it is NOT
#: applied: auto-pinning a task budget makes the guard hard-stop a normal run.
_WORKER_TASK_TOKEN_BUDGET = 1_000_000
_WORKER_TOOL_OUTPUT_MAX_BYTES = 32_768

_WORKER_COST_DEFAULTS: dict[str, Any] = {
    "prune_soft_token_threshold": _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD,
    "prune_soft_oversized_token_threshold": _WORKER_PRUNE_SOFT_OVERSIZED_TOKEN_THRESHOLD,
    "compaction_soft_token_threshold": _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
    "prune_stable_prefix_messages": _WORKER_PRUNE_STABLE_PREFIX_MESSAGES,
    "prune_recent_messages_protected": _WORKER_PRUNE_RECENT_MESSAGES_PROTECTED,
    "prune_think_recent_protected": _WORKER_PRUNE_THINK_RECENT_PROTECTED,
    "prune_think_min_chars": _WORKER_PRUNE_THINK_MIN_CHARS,
    "prune_tool_output_min_tokens": _WORKER_PRUNE_TOOL_OUTPUT_MIN_TOKENS,
    "prune_cooldown_steps": _WORKER_PRUNE_COOLDOWN_STEPS,
    "tool_output_max_bytes": _WORKER_TOOL_OUTPUT_MAX_BYTES,
    "async_compaction_enabled": False,
    "deferred_catalog_extensions_only": True,
    "skill_catalog_include_builtin": False,
    "convergence_gate_enabled": True,
}


def _apply_worker_cost_defaults(
    lc_cfg: Any,
    config_lc: dict[str, Any],
) -> None:
    """Bound context replay and total cost for a non-interactive run.

    Only fills fields the config did not set explicitly: an operator or a
    benchmark harness that pins ``loop_control`` keeps full control. ``None``
    defaults are never written, and invalid assignments surface instead of
    being silently swallowed.
    """
    if lc_cfg is None or getattr(lc_cfg, "non_interactive", False) is not True:
        return
    for field, value in _WORKER_COST_DEFAULTS.items():
        if field in config_lc or value is None:
            continue
        setattr(lc_cfg, field, value)


def _apply_cli_env_overrides(cfg: Config, provider_dict: dict[str, Any] | None) -> None:
    """Apply CLI / env overrides: non_interactive, thinking_effort, adaptive reasoning."""
    lc_cfg = getattr(cfg, "loop_control", None)
    raw_control = provider_dict.get("loop_control") if isinstance(provider_dict, dict) else None
    config_lc = raw_control if isinstance(raw_control, dict) else {}

    # non_interactive: explicit config field wins; else CLI/env computed value.
    if lc_cfg is not None and "non_interactive" not in config_lc:
        cli_value = getattr(base, "_default_non_interactive", None)
        env_raw = os.environ.get("KIMIX_NON_INTERACTIVE", "").strip().lower()
        env_value: bool | None = (
            True
            if env_raw in ("1", "true", "yes")
            else (False if env_raw in ("0", "false", "no") else None)
        )
        if cli_value is not None:
            lc_cfg.non_interactive = bool(cli_value)
        elif env_value is not None:
            lc_cfg.non_interactive = env_value

    # thinking_effort: CLI flag > KIMIX_THINKING_EFFORT > provider/config value.
    valid_efforts = ("off", "low", "medium", "high", "xhigh", "max")
    cli_effort = getattr(base, "_default_thinking_effort", None)
    env_effort = os.environ.get("KIMIX_THINKING_EFFORT", "").strip().lower() or None
    chosen_effort: str | None = None
    if isinstance(cli_effort, str) and cli_effort in valid_efforts:
        chosen_effort = cli_effort
    elif env_effort in valid_efforts:
        chosen_effort = env_effort
    if chosen_effort is not None:
        cfg.thinking_effort = chosen_effort  # type: ignore[assignment]
        explicit_default_thinking = (
            isinstance(provider_dict, dict) and "default_thinking" in provider_dict
        )
        if not explicit_default_thinking:
            cfg.default_thinking = chosen_effort != "off"

    # adaptive_reasoning_enabled: CLI flag > KIMIX_ADAPTIVE_REASONING.
    if lc_cfg is not None:
        cli_adaptive = getattr(base, "_default_adaptive_reasoning", None)
        env_adaptive = os.environ.get("KIMIX_ADAPTIVE_REASONING", "").strip().lower()
        if cli_adaptive is not None:
            lc_cfg.adaptive_reasoning_enabled = bool(cli_adaptive)
        elif env_adaptive in ("1", "true", "yes"):
            lc_cfg.adaptive_reasoning_enabled = True
        elif env_adaptive in ("0", "false", "no"):
            lc_cfg.adaptive_reasoning_enabled = False

    # Bound replay cost and prompt overhead without overriding reasoning effort.
    _apply_worker_cost_defaults(lc_cfg, config_lc)


def _create_config(provider_dict: dict[str, Any] | None = None) -> tuple[Config, dict[str, Any] | None]:
    from kimix.ui.printing import print_warning

    provider_dict = provider_dict if provider_dict is not None else base._default_provider
    cfg = Config()

    if provider_dict is None:
        try:
            provider_dict = orjson.loads(
                (Path(__file__).parent.parent / 'default_config.json').read_text(encoding='utf-8', errors='replace'))
            if not isinstance(provider_dict, dict):
                provider_dict = None
        except Exception:
            pass

    if provider_dict is not None:
        # Apply environment variables first.
        env = provider_dict.get("env")
        if isinstance(env, dict):
            for k, v in env.items():
                os.environ[k] = v

        # Validate required provider/model keys.
        assert provider_dict.get("type") is not None, "`provider_type` must be provided in config"
        assert isinstance(provider_dict.get("model"), str), "model(str) must be provided in config"
        assert provider_dict.get("url") is not None or provider_dict.get("base_url") is not None, "url must be provided in config"

        from kimi_cli.config import LLMModel, LLMProvider

        provider_flat_keys = (
            set(LLMModel.model_fields.keys())
            | set(LLMProvider.model_fields.keys())
            | {"url"}
        )

        # Build a normalized dict that matches the ``Config`` schema.
        config_data: dict[str, Any] = {
            key: value
            for key, value in provider_dict.items()
            if key in Config.model_fields and key not in provider_flat_keys
        }
        if "custom_provider_feature" not in config_data and "opencode" in provider_dict:
            config_data["opencode"] = provider_dict["opencode"]
        config_data["model"] = _build_llm_model(provider_dict)
        config_data["provider"] = _build_llm_provider(provider_dict)

        cfg = Config.model_validate(config_data)

    # --- Process-level CLI / env overrides (non-interactive, reasoning) ---
    try:
        _apply_cli_env_overrides(cfg, provider_dict)
    except Exception:
        pass

    token_budget = getattr(base, "_default_token_budget", None)
    if isinstance(token_budget, int) and not isinstance(token_budget, bool) and token_budget > 0:
        try:
            cfg.loop_control.task_token_budget = token_budget
        except Exception:
            pass
    # Hand the raw provider dict to the provider model so multi-account
    # rotation can reach the ``api_key`` array and ``_cached_index``: the
    # flattened ``LLMProvider`` schema only ever carries one resolved key.
    # ``create_llm`` reads this to install the bottom-of-loop rotation guard,
    # which is what makes a mid-session account switch invisible to callers.
    if cfg.provider is not None:
        try:
            cfg.provider._kimix_provider_dict = provider_dict
        except Exception:
            pass

        # Warn about unrecognized keys.
        unrecognized_keys = [k for k in provider_dict if k not in _get_config_recognized_keys()]
        if unrecognized_keys:
            print_warning(f"Unrecognized keys in provider_dict: {unrecognized_keys}")

    return cfg, provider_dict
