"""Adaptive reasoning budgets.

Computes a per-step ``thinking_effort`` from task phase, risk and uncertainty
and clamps it to the provider/model's ``supported_efforts``:

* trivial / pure lookup / simple edit with clean parse -> ``low`` (when
  supported)
* standard implementation / normal debugging -> configured default (``medium``)
* complex planning / high-risk file / repeated test failure / post-escalation
  debugging -> ``high``

Opt-in via ``LoopControl.adaptive_reasoning_enabled`` (default ``False``) so
existing static ``thinking_effort`` behavior is preserved and users/benchmarks
can A/B compare directly.  The module is pure/synchronous and never raises.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

__all__ = [
    "EFFORT_RANKS",
    "ReasoningBudgetDecision",
    "clamp_effort",
    "clamp_reasoning_effort",
    "compute_reasoning_budget",
    "compute_reasoning_effort",
    "maybe_compute_step_effort",
    "normalize_supported_efforts",
    "resolve_supported_efforts",
    "select_reasoning_effort",
]

EFFORT_RANKS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
_DEFAULT_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})
_HIGH_PHASES: frozenset[str] = frozenset(
    {"plan", "planning", "design", "architecture", "debug_escalated", "escalated"}
)
_LOW_PHASES: frozenset[str] = frozenset(
    {"lookup", "read", "explore", "exploration", "simple_edit", "trivial", "parse_check"}
)


def _norm_effort(value: Any, *, default: str = "medium") -> str:
    text = str(value or "").strip().lower()
    if text in EFFORT_RANKS:
        return text
    return default


def normalize_supported_efforts(supported: Any) -> tuple[str, ...]:
    """Normalize an effort collection into a ranked, de-duplicated tuple.

    ``off`` is not an effort rank and is ignored.  Accepts ``None``, a single
    string, a set/list/tuple, or a mapping whose ``supported_efforts`` key
    holds one of those.
    """
    try:
        if supported is None:
            return ()
        if isinstance(supported, Mapping):
            supported = supported.get("supported_efforts")
            if supported is None:
                return ()
        if isinstance(supported, str):
            raw = [supported]
        elif isinstance(supported, (set, frozenset, list, tuple)):
            raw = list(supported)
        else:
            try:
                raw = list(iter(supported))
            except TypeError:
                return ()
        seen: set[str] = set()
        for item in raw:
            text = str(item or "").strip().lower()
            if text in EFFORT_RANKS:
                seen.add(text)
        return tuple(rank for rank in EFFORT_RANKS if rank in seen)
    except Exception:
        return ()


def resolve_supported_efforts(source: Any) -> tuple[str, ...]:
    """Best-effort extraction of supported efforts from provider/model objects."""
    try:
        if source is None:
            return ()
        if isinstance(source, (str, set, frozenset, list, tuple, Mapping)):
            normalized = normalize_supported_efforts(source)
            if normalized or isinstance(source, str):
                return normalized
        # Direct attributes (LLMModel.supported_efforts, provider._supported_efforts).
        for attr in ("supported_efforts", "_supported_efforts"):
            try:
                raw = getattr(source, attr, None)
            except Exception:
                raw = None
            normalized = normalize_supported_efforts(raw)
            if normalized:
                return normalized
        # Nested model_config / config.model / chat_provider.
        for attr in ("model_config", "config", "chat_provider", "llm"):
            try:
                nested = getattr(source, attr, None)
            except Exception:
                nested = None
            if nested is None or nested is source:
                continue
            normalized = resolve_supported_efforts(nested)
            if normalized:
                return normalized
        return ()
    except Exception:
        return ()


def clamp_reasoning_effort(
    effort: str, supported_efforts: Iterable[str] | str | None
) -> tuple[str, bool]:
    """Clamp *effort* to the nearest supported rank.

    Returns ``(selected_effort, clamped)``.  When no supported ranks are known
    the requested effort passes through unchanged.
    """
    requested = _norm_effort(effort)
    supported = resolve_supported_efforts(supported_efforts)
    if not supported:
        return requested, False
    if requested in supported:
        return requested, False
    try:
        target_index = EFFORT_RANKS.index(requested)
        candidates = sorted(
            (EFFORT_RANKS.index(rank), rank) for rank in supported
        )
        best_rank = min(
            candidates,
            key=lambda item: (abs(item[0] - target_index), item[0]),
        )[1]
        return best_rank, best_rank != requested
    except Exception:
        return requested, False


@dataclass(slots=True)
class ReasoningBudgetDecision:
    """Computed per-step reasoning effort plus its clamped selection."""

    level: str = "default"
    effort: str = "medium"
    selected_effort: str = "medium"
    supported_efforts: tuple[str, ...] = ()
    clamped: bool = False
    reason: str = ""
    triggers: list[str] = field(default_factory=list)
    default_effort: str = "medium"

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "effort": self.effort,
            "selected_effort": self.selected_effort,
            "supported_efforts": list(self.supported_efforts),
            "clamped": bool(self.clamped),
            "reason": self.reason,
            "triggers": list(self.triggers),
            "default_effort": self.default_effort,
        }


def _uncertainty_is_high(uncertainty: Any) -> bool:
    if isinstance(uncertainty, bool):
        return uncertainty
    if isinstance(uncertainty, (int, float)):
        return float(uncertainty) >= 0.66
    text = str(uncertainty or "").strip().lower()
    return text in {"high", "uncertain", "ambiguous", "unknown"}


def compute_reasoning_effort(
    *,
    complexity: str = "standard",
    risk_level: str = "low",
    phase: str = "",
    planning: bool = False,
    pure_lookup: bool = False,
    simple_edit_clean_parse: bool = False,
    repeated_test_failure: bool = False,
    consecutive_failures: int = 0,
    post_escalation: bool = False,
    uncertainty: Any = 0.0,
    default_effort: str = "medium",
    max_effort: str = "high",
    supported_efforts: Iterable[str] | str | None = None,
    enabled: bool = True,
) -> ReasoningBudgetDecision:
    """Derive the per-step ``thinking_effort`` (deterministic, failure-isolated)."""
    try:
        default = _norm_effort(default_effort, default="medium")
        if default not in _DEFAULT_EFFORTS:
            default = "medium"
        supported = resolve_supported_efforts(supported_efforts)
        complexity_text = str(complexity or "standard").strip().lower()
        risk_text = str(risk_level or "low").strip().lower()
        phase_text = str(phase or "").strip().lower()

        high_triggers: list[str] = []
        if risk_text in {"high", "critical", "high_risk"}:
            high_triggers.append("high_risk")
        if complexity_text in {"complex", "hard", "advanced"}:
            high_triggers.append("complex_task")
        if planning or phase_text in _HIGH_PHASES:
            high_triggers.append("planning")
        if repeated_test_failure:
            high_triggers.append("repeated_test_failure")
        try:
            failures_count = int(consecutive_failures or 0)
        except (TypeError, ValueError):
            failures_count = 0
        if failures_count >= 2:
            high_triggers.append("repeated_failures")
        if post_escalation:
            high_triggers.append("post_escalation")
        if _uncertainty_is_high(uncertainty):
            high_triggers.append("high_uncertainty")

        low_triggers: list[str] = []
        if not high_triggers:
            if complexity_text in {"trivial", "exploration", "explore", "simple"}:
                low_triggers.append("trivial_task")
            if pure_lookup:
                low_triggers.append("pure_lookup")
            if simple_edit_clean_parse:
                low_triggers.append("simple_edit_clean_parse")
            if phase_text in _LOW_PHASES:
                low_triggers.append(f"phase:{phase_text}")

        if high_triggers:
            level = "high"
            effort = "high"
            triggers = high_triggers
            reason = "high effort: " + ", ".join(high_triggers)
        elif low_triggers:
            level = "low"
            effort = "low"
            triggers = low_triggers
            reason = "low effort: " + ", ".join(low_triggers)
        else:
            level = "default"
            effort = default
            triggers = []
            reason = f"standard step uses configured default effort '{default}'"

        selected, clamped = clamp_reasoning_effort(effort, supported)
        if clamped:
            reason = (
                f"{reason}; clamped '{effort}' to '{selected}' "
                f"(supported: {', '.join(supported)})"
            )
        ceiling = _norm_effort(max_effort, default="high")
        if EFFORT_RANKS.index(selected) > EFFORT_RANKS.index(ceiling):
            reason = f"{reason}; capped '{selected}' to '{ceiling}' (max_effort)"
            selected = ceiling
            clamped = True
        if not enabled:
            reason = f"{reason} (adaptive reasoning disabled; decision computed only)"
        return ReasoningBudgetDecision(
            level=level,
            effort=effort,
            selected_effort=selected,
            supported_efforts=supported,
            clamped=clamped,
            reason=reason,
            triggers=list(triggers),
            default_effort=default,
        )
    except Exception as exc:  # noqa: BLE001 — budget computation must never break a step
        return ReasoningBudgetDecision(
            level="default",
            effort="medium",
            selected_effort="medium",
            reason=f"reasoning budget error ({type(exc).__name__}); using medium",
        )


def compute_reasoning_budget(**kwargs: Any) -> ReasoningBudgetDecision:
    """Alias for :func:`compute_reasoning_effort` (stable public name)."""
    return compute_reasoning_effort(**kwargs)


# Common descriptive aliases kept for callers/tests.
select_reasoning_effort = compute_reasoning_effort
clamp_effort = clamp_reasoning_effort


def maybe_compute_step_effort(
    *, enabled: bool, **kwargs: Any
) -> ReasoningBudgetDecision | None:
    """Return a decision only when adaptive reasoning is enabled (opt-in)."""
    if not enabled:
        return None
    return compute_reasoning_effort(enabled=True, **kwargs)
