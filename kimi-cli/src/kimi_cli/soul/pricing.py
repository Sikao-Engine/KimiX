"""Model pricing table and USD cost estimation for task accounting.

The table ships conservative USD-per-million-token prices for the common
provider families (Kimi/Moonshot, DeepSeek, Anthropic Claude, OpenAI GPT,
Google Gemini, Qwen, MiniMax, GLM, Grok, Mistral, Llama).  Provider prices
change frequently, so callers may override any model (or prefix) via
``config.pricing`` / ``Config.pricing`` or the ``"pricing"`` map in
``<work_dir>/.kimix/config.json``.

Unknown models never pretend to be free: :func:`estimate_cost_usd` returns
``(0.0, False)`` when no pricing entry matches, so callers can surface the
``pricing_known=False`` flag instead of reporting a fabricated $0.00 cost.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson
import regex as re

__all__ = [
    "DEFAULT_PRICING",
    "ModelPricing",
    "estimate_cost_usd",
    "format_usd",
    "load_pricing_overrides",
    "normalize_model_name",
    "pricing_overrides_from_config",
    "resolve_pricing",
]


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Per-model USD prices, expressed per 1,000,000 tokens."""

    input_per_mtok: float
    """USD per 1M uncached input tokens."""
    output_per_mtok: float
    """USD per 1M output tokens (including reasoning tokens unless priced separately)."""
    cache_read_per_mtok: float = 0.0
    """USD per 1M input tokens served from the provider prompt cache."""
    cache_write_per_mtok: float = 0.0
    """USD per 1M input tokens written to the provider prompt cache."""
    reasoning_per_mtok: float | None = None
    """USD per 1M reasoning tokens. Defaults to ``output_per_mtok`` when None."""

    @property
    def reasoning_rate(self) -> float:
        return self.output_per_mtok if self.reasoning_per_mtok is None else self.reasoning_per_mtok

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_per_mtok": float(self.input_per_mtok),
            "output_per_mtok": float(self.output_per_mtok),
            "cache_read_per_mtok": float(self.cache_read_per_mtok),
            "cache_write_per_mtok": float(self.cache_write_per_mtok),
            "reasoning_per_mtok": (
                None if self.reasoning_per_mtok is None else float(self.reasoning_per_mtok)
            ),
        }

    @classmethod
    def from_any(cls, value: Any) -> ModelPricing | None:
        """Coerce a mapping / dataclass-like object into a :class:`ModelPricing`."""
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            def _get(*names: str) -> Any:
                for name in names:
                    if name in value:
                        return value[name]
                return None

            input_rate = _get("input_per_mtok", "input", "input_usd_per_mtok")
            output_rate = _get("output_per_mtok", "output", "output_usd_per_mtok")
            if input_rate is None or output_rate is None:
                return None
            try:
                return cls(
                    input_per_mtok=float(input_rate),
                    output_per_mtok=float(output_rate),
                    cache_read_per_mtok=float(
                        _get("cache_read_per_mtok", "cache_read", "cache_read_usd_per_mtok") or 0.0
                    ),
                    cache_write_per_mtok=float(
                        _get("cache_write_per_mtok", "cache_write", "cache_creation_per_mtok") or 0.0
                    ),
                    reasoning_per_mtok=(
                        None
                        if _get("reasoning_per_mtok", "reasoning") is None
                        else float(_get("reasoning_per_mtok", "reasoning"))
                    ),
                )
            except (TypeError, ValueError):
                return None
        try:
            input_rate = getattr(value, "input_per_mtok")
            output_rate = getattr(value, "output_per_mtok")
            return cls(
                input_per_mtok=float(input_rate),
                output_per_mtok=float(output_rate),
                cache_read_per_mtok=float(getattr(value, "cache_read_per_mtok", 0.0) or 0.0),
                cache_write_per_mtok=float(getattr(value, "cache_write_per_mtok", 0.0) or 0.0),
                reasoning_per_mtok=(
                    None
                    if getattr(value, "reasoning_per_mtok", None) is None
                    else float(getattr(value, "reasoning_per_mtok"))
                ),
            )
        except (AttributeError, TypeError, ValueError):
            return None


#: Built-in pricing table, normalized-substring matched in priority order
#: (more specific entries first).  Prices are conservative USD / 1M tokens.
DEFAULT_PRICING: tuple[tuple[tuple[str, ...], ModelPricing], ...] = (
    # ── Kimi / Moonshot ────────────────────────────────────────────────
    (
        ("kimi-k2-thinking", "kimi-k2-thinking-turbo"),
        ModelPricing(0.6, 2.5, cache_read_per_mtok=0.15),
    ),
    (
        ("kimi-k2", "kimi-latest", "moonshot-v1", "moonshot"),
        ModelPricing(0.6, 2.5, cache_read_per_mtok=0.15),
    ),
    (
        ("kimi-k1", "kimi-thinking", "kimi-for-coding", "kimi"),
        ModelPricing(2.0, 8.0, cache_read_per_mtok=0.5),
    ),
    # ── DeepSeek ───────────────────────────────────────────────────────
    (
        ("deepseek-reasoner", "deepseek-r1"),
        ModelPricing(0.55, 2.19, cache_read_per_mtok=0.14),
    ),
    (
        ("deepseek-chat", "deepseek-v3", "deepseek-coder", "deepseek"),
        ModelPricing(0.27, 1.1, cache_read_per_mtok=0.07),
    ),
    # ── Anthropic Claude ───────────────────────────────────────────────
    (
        ("claude-opus", "claude-3-opus", "claude-4-opus", "opus"),
        ModelPricing(15.0, 75.0, cache_read_per_mtok=1.5, cache_write_per_mtok=18.75),
    ),
    (
        ("claude-sonnet", "claude-3-5-sonnet", "claude-3-7-sonnet", "sonnet"),
        ModelPricing(3.0, 15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=3.75),
    ),
    (
        ("claude-haiku", "haiku"),
        ModelPricing(1.0, 5.0, cache_read_per_mtok=0.1, cache_write_per_mtok=1.25),
    ),
    (
        ("claude",),
        ModelPricing(3.0, 15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=3.75),
    ),
    # ── OpenAI GPT / reasoning models ──────────────────────────────────
    (
        ("gpt-5",),
        ModelPricing(1.25, 10.0, cache_read_per_mtok=0.125),
    ),
    (
        ("gpt-4.1", "gpt-4-1"),
        ModelPricing(2.0, 8.0, cache_read_per_mtok=0.5),
    ),
    (
        ("gpt-4o",),
        ModelPricing(2.5, 10.0, cache_read_per_mtok=1.25),
    ),
    (
        ("gpt-4-turbo", "gpt-4", "gpt-3.5"),
        ModelPricing(10.0, 30.0, cache_read_per_mtok=3.0),
    ),
    (
        ("o4-mini", "o3-mini", "o3", "o1"),
        ModelPricing(2.0, 8.0, cache_read_per_mtok=0.5),
    ),
    # ── Google Gemini ──────────────────────────────────────────────────
    (
        ("gemini-2.5-pro", "gemini-2.0-pro", "gemini-pro"),
        ModelPricing(1.25, 10.0, cache_read_per_mtok=0.31),
    ),
    (
        ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash", "gemini"),
        ModelPricing(0.3, 2.5, cache_read_per_mtok=0.075),
    ),
    # ── Qwen ───────────────────────────────────────────────────────────
    (
        ("qwen3", "qwen-max", "qwen-plus", "qwen-turbo", "qwen"),
        ModelPricing(0.4, 1.2, cache_read_per_mtok=0.1),
    ),
    # ── MiniMax ────────────────────────────────────────────────────────
    (
        ("minimax",),
        ModelPricing(0.3, 1.2, cache_read_per_mtok=0.05),
    ),
    # ── Zhipu GLM ──────────────────────────────────────────────────────
    (
        ("glm-4", "glm4", "glm"),
        ModelPricing(0.4, 1.2, cache_read_per_mtok=0.08),
    ),
    # ── xAI Grok ───────────────────────────────────────────────────────
    (
        ("grok-4", "grok-3", "grok"),
        ModelPricing(3.0, 15.0, cache_read_per_mtok=0.75),
    ),
    # ── Mistral / Llama ────────────────────────────────────────────────
    (
        ("mistral", "mixtral"),
        ModelPricing(0.5, 1.5),
    ),
    (
        ("llama",),
        ModelPricing(0.5, 1.0),
    ),
)

_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def normalize_model_name(model: str) -> str:
    """Lowercase *model* and strip separators so prefix matching is forgiving."""
    return _NORMALIZE_RE.sub("", (model or "").lower())


def _resolve_overrides(
    model_norm: str, model_lower: str, overrides: Mapping[str, Any] | None
) -> ModelPricing | None:
    if not overrides:
        return None
    normalized: list[tuple[str, str, ModelPricing]] = []
    for key, raw in overrides.items():
        if not isinstance(key, str) or not key.strip():
            continue
        pricing = ModelPricing.from_any(raw)
        if pricing is None:
            continue
        key_lower = key.strip().lower()
        # Exact (case-insensitive) model-name match wins immediately.
        if key_lower == model_lower:
            return pricing
        normalized.append((normalize_model_name(key), key_lower, pricing))
    # Longest normalized substring match (more specific override wins).
    best: tuple[int, ModelPricing] | None = None
    for key_norm, _key_lower, pricing in normalized:
        if key_norm and key_norm in model_norm:
            if best is None or len(key_norm) > best[0]:
                best = (len(key_norm), pricing)
    return best[1] if best is not None else None


def resolve_pricing(
    model: str, overrides: Mapping[str, Any] | None = None
) -> ModelPricing | None:
    """Resolve *model* to a :class:`ModelPricing`, or ``None`` when unknown."""
    model_lower = (model or "").strip().lower()
    model_norm = normalize_model_name(model)
    if not model_norm:
        return None
    override = _resolve_overrides(model_norm, model_lower, overrides)
    if override is not None:
        return override
    for aliases, pricing in DEFAULT_PRICING:
        for alias in aliases:
            alias_norm = normalize_model_name(alias)
            if alias_norm and alias_norm in model_norm:
                return pricing
    return None


def estimate_cost_usd(
    model: str,
    *,
    input_other: int,
    output: int,
    cache_read: int = 0,
    cache_write: int = 0,
    reasoning: int = 0,
    overrides: Mapping[str, Any] | None = None,
) -> tuple[float, bool]:
    """Estimate the USD cost of one LLM call.

    Returns ``(cost_usd, pricing_known)``.  When *model* is unrecognized and no
    override matches, returns ``(0.0, False)`` so callers never claim a known
    $0.00 price.

    Reasoning tokens are treated as a subset of ``output`` (as OpenAI-style
    providers report them): only the non-reasoning remainder is billed at the
    output rate and the reasoning portion at the reasoning rate (which defaults
    to the output rate).
    """
    pricing = resolve_pricing(model, overrides)
    if pricing is None:
        return 0.0, False
    input_other_n = max(int(input_other or 0), 0)
    output_n = max(int(output or 0), 0)
    cache_read_n = max(int(cache_read or 0), 0)
    cache_write_n = max(int(cache_write or 0), 0)
    reasoning_n = max(int(reasoning or 0), 0)

    if reasoning_n and output_n >= reasoning_n:
        visible_output = output_n - reasoning_n
        output_cost_mtok = (
            visible_output * pricing.output_per_mtok
            + reasoning_n * pricing.reasoning_rate
        )
    elif reasoning_n and output_n < reasoning_n:
        # Provider reported reasoning separately from a (smaller) output count.
        output_cost_mtok = reasoning_n * pricing.reasoning_rate
    else:
        output_cost_mtok = output_n * pricing.output_per_mtok

    total_per_mtok = (
        input_other_n * pricing.input_per_mtok
        + cache_read_n * pricing.cache_read_per_mtok
        + cache_write_n * pricing.cache_write_per_mtok
        + output_cost_mtok
    )
    return float(total_per_mtok / 1_000_000), True


def format_usd(cost_usd: float) -> str:
    """Format a USD amount with enough precision for sub-cent step costs."""
    cost = float(cost_usd or 0.0)
    if cost >= 1.0:
        return f"${cost:.2f}"
    if cost >= 0.01:
        return f"${cost:.4f}"
    return f"${cost:.6f}"


def load_pricing_overrides(
    work_dir: str | Path | Any | None = None,
    config_pricing: Mapping[str, Any] | None = None,
) -> dict[str, ModelPricing]:
    """Collect pricing overrides from ``.kimix/config.json`` and *config_pricing*.

    Explicit ``config_pricing`` entries (e.g. ``Config.pricing`` from the
    active provider config) win over the repo-level ``"pricing"`` map.  All
    I/O errors are swallowed so pricing resolution never breaks a turn.
    """
    merged: dict[str, ModelPricing] = {}
    if work_dir is not None:
        try:
            cfg_path = Path(str(work_dir)) / ".kimix" / "config.json"
            if cfg_path.is_file():
                raw = orjson.loads(cfg_path.read_bytes())
                if isinstance(raw, dict):
                    repo_pricing = raw.get("pricing")
                    if isinstance(repo_pricing, Mapping):
                        for key, value in repo_pricing.items():
                            pricing = ModelPricing.from_any(value)
                            if isinstance(key, str) and pricing is not None:
                                merged[key] = pricing
        except Exception:  # noqa: BLE001 — pricing overrides are best-effort
            pass
    if isinstance(config_pricing, Mapping):
        for key, value in config_pricing.items():
            pricing = ModelPricing.from_any(value)
            if isinstance(key, str) and pricing is not None:
                merged[key] = pricing
    return merged


def pricing_overrides_from_config(
    config: Any, work_dir: str | Path | Any | None = None
) -> dict[str, ModelPricing]:
    """Read ``config.pricing`` (if present) merged with repo-level overrides."""
    pricing: Any = None
    if config is not None:
        pricing = getattr(config, "pricing", None)
        if pricing is None and isinstance(config, Mapping):
            pricing = config.get("pricing")
    return load_pricing_overrides(work_dir, pricing if isinstance(pricing, Mapping) else None)
