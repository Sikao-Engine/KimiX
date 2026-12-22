"""Benchmark profile loading and config override application (Phase 6 §2.1).

A profile is a small YAML/JSON document selecting model, runs per task,
LoopControl feature overrides, and budgets::

    model: kimi
    runs_per_task: 3
    features:
      verification_gate_enabled: true
    loop_control_overrides:
      context_pruning_enabled: true

``apply_profile_to_config`` returns the *same* config object when the profile
carries no config overrides (pinned by
``test_apply_profile_noop_without_overrides``), validates every override key
against ``kimi_cli.config.LoopControl.model_fields``, and otherwise merges
into a deep copy of the config.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson
import yaml

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kimi_cli.config import Config

__all__ = [
    "ALLOWED_PROFILE_KEYS",
    "apply_profile_to_config",
    "load_profile",
]

ALLOWED_PROFILE_KEYS = frozenset(
    {
        "model",
        "runs_per_task",
        "features",
        "loop_control_overrides",
        "token_budget",
        "cost_budget_usd",
        "description",
        "provider",
    }
)


def load_profile(path: Path | str) -> dict[str, Any]:
    """Load and validate a benchmark profile (YAML or JSON).

    Raises ``ValueError("... not readable ...")`` when the file is missing or
    unparseable, and ``ValueError("unknown keys ...")`` for unknown top-level
    keys.
    """
    profile_path = Path(path)
    if not profile_path.is_file():
        raise ValueError(f"profile {profile_path} not readable: file does not exist")
    try:
        text = profile_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"profile {profile_path} not readable: {exc}") from exc
    data: Any
    if profile_path.suffix.lower() == ".json":
        try:
            data = orjson.loads(text)
        except (orjson.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"profile {profile_path} not readable: {exc}") from exc
    else:
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"profile {profile_path} not readable: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"profile {profile_path} not readable: top level must be a mapping")
    unknown = sorted(str(key) for key in data if key not in ALLOWED_PROFILE_KEYS)
    if unknown:
        raise ValueError(
            f"profile {profile_path} contains unknown keys: {', '.join(unknown)}"
        )
    return dict(data)


def _validate_loop_control_fields(updates: Mapping[str, Any]) -> None:
    from kimi_cli.config import LoopControl

    valid = set(LoopControl.model_fields)
    unknown = sorted(str(key) for key in updates if key not in valid)
    if unknown:
        raise ValueError(f"unknown LoopControl fields: {', '.join(unknown)}")


def apply_profile_to_config(profile: Mapping[str, Any], config: "Config") -> "Config":
    """Apply profile LoopControl overrides to a deep copy of *config*.

    Returns *config* unchanged (same object identity) when the profile contains
    no ``loop_control_overrides`` / ``features`` entries.
    """
    profile = profile or {}
    raw_features = profile.get("features") or {}
    raw_overrides = profile.get("loop_control_overrides") or {}
    if not isinstance(raw_features, Mapping):
        raise ValueError("profile 'features' must be a mapping")
    if not isinstance(raw_overrides, Mapping):
        raise ValueError("profile 'loop_control_overrides' must be a mapping")
    if not raw_features and not raw_overrides:
        return config

    combined: dict[str, Any] = {}
    combined.update(dict(raw_features))
    combined.update(dict(raw_overrides))
    _validate_loop_control_fields(combined)

    from kimi_cli.config import LoopControl

    merged_loop = LoopControl.model_validate(
        {**config.loop_control.model_dump(), **{str(k): v for k, v in combined.items()}}
    )
    new_config = config.model_copy(deep=True)
    new_config.loop_control = merged_loop
    return new_config
