"""Typed per-repository policy for ``.kimix/config.json``.

The model is backward compatible with every legacy key already consumed by
the CLI/server (``protected_write_paths``, ``protected_read_paths``,
``forbidden_commands``, ``skill_dirs``, ``server_processes``, ``shell``,
``edit`` ...) and accepts unknown extension keys (``extra="allow"``) so newer
or third-party sections never fail validation.

Typed sections:

* top-level ``build_commands`` / ``test_commands`` /
  ``format_commands`` (extension → argv list) / ``required_checks`` /
  ``high_risk_paths``
* ``scope`` (``editable_allowlist``, ``outside_workspace_read``,
  ``test_scope``, ``max_subagents`` — default 16, replacing the old
  unconstrained 128 in the swarm tool)
* ``budgets`` (``task_token_budget``)
* ``routing`` (``preferred_models`` complexity tier → provider/model role)

:func:`load_repo_policy` is failure-isolated and cached by file
``(mtime_ns, size)``.  An invalid config degrades to the default policy with a
warning instead of breaking startup — :func:`parse_repo_policy` raises so
callers/tests can validate explicitly.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import orjson
from pydantic import BaseModel, ConfigDict, Field, field_validator

from kimi_cli.utils.logging import logger

__all__ = [
    "BudgetPolicy",
    "DEFAULT_MAX_SUBAGENTS",
    "RepoPolicy",
    "RoutingPolicy",
    "ScopePolicy",
    "clear_policy_cache",
    "load_repo_policy",
    "parse_repo_policy",
    "policy_max_subagents",
    "read_repo_config_raw",
]

DEFAULT_MAX_SUBAGENTS = 16
#: Explicit policy ceiling for ``scope.max_subagents`` (default 16, up to 64).
MAX_SUBAGENTS_CEILING = 64


def _coerce_str_list(value: Any, *, field_name: str) -> list[str]:
    """Accept a single string or a list/tuple of strings; reject other types."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise ValueError(f"{field_name} entries must be strings")
            text = item.strip()
            if text:
                out.append(text)
        return out
    raise ValueError(f"{field_name} must be a string or a list of strings")


class ScopePolicy(BaseModel):
    """Workspace scope / subagent limits."""

    model_config = ConfigDict(extra="allow")

    editable_allowlist: list[str] | None = Field(default=None)
    outside_workspace_read: Literal["allow", "warn", "block"] = Field(default="allow")
    test_scope: list[str] | None = Field(default=None)
    max_subagents: int = Field(default=DEFAULT_MAX_SUBAGENTS, ge=1, le=64)

    @field_validator("editable_allowlist", "test_scope", mode="before")
    @classmethod
    def _validate_optional_list(cls, value: Any, info: Any) -> list[str] | None:
        if value is None:
            return None
        return _coerce_str_list(value, field_name=str(info.field_name))


class BudgetPolicy(BaseModel):
    """Optional task-level budget defaults from the repository policy."""

    model_config = ConfigDict(extra="allow")

    task_token_budget: int | None = Field(default=None, ge=1)

    @field_validator("task_token_budget", mode="before")
    @classmethod
    def _reject_bool(cls, value: Any, info: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError(f"{info.field_name} must be numeric")
        return value


class RoutingPolicy(BaseModel):
    """Trace-driven routing hints."""

    model_config = ConfigDict(extra="allow")

    preferred_models: dict[str, str] = Field(default_factory=dict)

    @field_validator("preferred_models", mode="before")
    @classmethod
    def _validate_preferred_models(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("routing.preferred_models must be an object")
        out: dict[str, str] = {}
        for key, raw in value.items():
            if not isinstance(key, str) or not isinstance(raw, str):
                raise ValueError("routing.preferred_models must map strings to strings")
            if key.strip() and raw.strip():
                out[key.strip()] = raw.strip()
        return out


class RepoPolicy(BaseModel):
    """Backward-compatible typed model over ``<work_dir>/.kimix/config.json``."""

    model_config = ConfigDict(extra="allow")

    # ── legacy keys (preserved verbatim) ─────────────────────────────────
    protected_write_paths: list[str] = Field(default_factory=list)
    protected_read_paths: list[str] = Field(default_factory=list)
    forbidden_commands: list[str] = Field(default_factory=list)
    skill_dirs: list[str] = Field(default_factory=list)
    server_processes: list[Any] = Field(default_factory=list)
    shell: Any = Field(default=None)
    edit: dict[str, Any] = Field(default_factory=dict)

    # ── Workflow keys ──────────────────────────────────────────
    build_commands: list[str] = Field(default_factory=list)
    test_commands: list[str] = Field(default_factory=list)
    format_commands: dict[str, list[str]] = Field(default_factory=dict)
    required_checks: list[str] = Field(default_factory=list)
    high_risk_paths: list[str] = Field(default_factory=list)

    # ── extended sections ────────────────────────────────────────────────
    scope: ScopePolicy = Field(default_factory=ScopePolicy)
    budgets: BudgetPolicy = Field(default_factory=BudgetPolicy)
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)

    @field_validator(
        "protected_write_paths",
        "protected_read_paths",
        "forbidden_commands",
        "skill_dirs",
        "build_commands",
        "test_commands",
        "required_checks",
        "high_risk_paths",
        mode="before",
    )
    @classmethod
    def _validate_str_list(cls, value: Any, info: Any) -> list[str]:
        return _coerce_str_list(value, field_name=str(info.field_name))

    @field_validator("server_processes", mode="before")
    @classmethod
    def _validate_server_processes(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, (list, tuple)):
            return list(value)
        raise ValueError("server_processes must be a list")

    @field_validator("edit", mode="before")
    @classmethod
    def _validate_edit(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return dict(value)
        raise ValueError("edit must be an object")

    @field_validator("format_commands", mode="before")
    @classmethod
    def _validate_format_commands(cls, value: Any) -> dict[str, list[str]]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("format_commands must be an object")
        out: dict[str, list[str]] = {}
        for key, raw in value.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError("format_commands keys must be non-empty strings")
            if isinstance(raw, str):
                cmd = raw.strip()
                out[key.strip()] = [cmd] if cmd else []
            elif isinstance(raw, (list, tuple)) and all(
                isinstance(part, str) for part in raw
            ):
                out[key.strip()] = [str(part) for part in raw if str(part).strip()]
            else:
                raise ValueError(
                    f"format_commands[{key!r}] must be a string or a list of strings"
                )
        return out

    @field_validator("scope", "budgets", "routing", mode="before")
    @classmethod
    def _validate_sections(cls, value: Any, info: Any) -> Any:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError(f"{info.field_name} must be an object")
        return dict(value)


# ---------------------------------------------------------------------------
# Loading / caching
# ---------------------------------------------------------------------------

_POLICY_CACHE: dict[str, tuple[tuple[int, int] | None, RepoPolicy]] = {}
_CACHE_LOCK = threading.RLock()


def parse_repo_policy(data: Mapping[str, Any]) -> RepoPolicy:
    """Validate a parsed config mapping (raises ``ValidationError`` on bad types)."""
    if not isinstance(data, Mapping):
        raise ValueError(".kimix/config.json must contain a JSON object")
    return RepoPolicy.model_validate(dict(data))


def policy_path(work_dir: str | Path | None) -> Path | None:
    if work_dir is None:
        return None
    text = str(work_dir).strip()
    if not text or text.startswith("<"):
        return None
    return Path(text) / ".kimix" / "config.json"


def clear_policy_cache() -> None:
    with _CACHE_LOCK:
        _POLICY_CACHE.clear()


def load_repo_policy(work_dir: str | Path | None) -> RepoPolicy:
    """Load + cache ``<work_dir>/.kimix/config.json`` (failure-isolated).

    Never raises: missing/invalid files degrade to the default ``RepoPolicy``.
    """
    try:
        path = policy_path(work_dir)
        if path is None:
            return RepoPolicy()
        try:
            st = path.stat()
            sig: tuple[int, int] | None = (st.st_mtime_ns, st.st_size)
        except OSError:
            sig = None
        cache_key = str(path)
        with _CACHE_LOCK:
            cached = _POLICY_CACHE.get(cache_key)
            if cached is not None and cached[0] == sig:
                return cached[1]
        if sig is None:
            policy = RepoPolicy()
        else:
            raw = orjson.loads(path.read_bytes())
            if not isinstance(raw, Mapping):
                raise ValueError(".kimix/config.json must contain a JSON object")
            policy = RepoPolicy.model_validate(dict(raw))
        with _CACHE_LOCK:
            _POLICY_CACHE[cache_key] = (sig, policy)
        return policy
    except Exception as exc:  # noqa: BLE001 — bad policy must never break startup
        logger.warning(
            "Ignoring invalid repository policy at {path}: {err}",
            path=policy_path(work_dir),
            err=exc,
        )
        return RepoPolicy()


def read_repo_config_raw(work_dir: str | Path | None) -> dict[str, Any]:
    """Read the raw ``<work_dir>/.kimix/config.json`` object ({} on any error)."""
    path = policy_path(work_dir)
    if path is None:
        return {}
    try:
        if not path.is_file():
            return {}
        data = orjson.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def policy_max_subagents(work_dir: str | Path | None) -> int:
    """Return the repository's ``scope.max_subagents`` (default 16, max 64)."""
    policy = load_repo_policy(work_dir)
    try:
        return min(MAX_SUBAGENTS_CEILING, max(1, int(policy.scope.max_subagents)))
    except Exception:
        return DEFAULT_MAX_SUBAGENTS
