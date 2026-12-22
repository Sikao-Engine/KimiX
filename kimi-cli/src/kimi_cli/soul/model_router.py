"""Trace-driven model routing and evidence-based capability escalation.

Phase 6 Part B (§2.7): all orchestration policies are config-gated, observable
in ``token_ledger.jsonl`` and deterministic enough to test standalone.

* :func:`select_model_role` consumes the Phase 4
  :func:`~kimi_cli.soul.task_plan.classify_task_profile` profile and maps
  complexity tiers onto configured provider roles:

  - trivial / exploration -> fast/cheap role (``researcher`` / ``sub_agent``)
  - standard              -> ``primary``
  - complex / high risk   -> dedicated strong role when configured, else primary

  When routing is disabled or only one provider is configured the decision is
  a pure pass-through (zero regressions for single-model setups).
* :func:`evaluate_capability_escalation` + :class:`CapabilityEscalationController`
  implement evidence-based capability escalation, deliberately separate from
  transport/availability failover (5xx/rate-limit backup rotation lives in
  ``kimix.utils.prompting``).  Escalation triggers after >= 2 distinct
  implementation_bug / verification strategies or a high-risk path failure and
  is strictly bounded to one escalation per turn.
* :func:`maybe_record_routing_decision` and
  :func:`maybe_record_capability_escalation` append observability records to
  ``token_ledger.jsonl`` (escalation records carry ``call_kind="escalated"``).

The module is pure/synchronous and failure-isolated; ``kimix`` imports are
lazy because ``kimi_cli`` must not import ``kimix`` at module load time.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import orjson

__all__ = [
    "CapabilityEscalationController",
    "EscalationDecision",
    "PRIMARY_ROLE",
    "RouteDecision",
    "RoutingContext",
    "build_escalation_context",
    "build_role_llm",
    "configured_role_names",
    "evaluate_capability_escalation",
    "maybe_record_capability_escalation",
    "maybe_record_routing_decision",
    "render_escalation_context",
    "resolve_role_provider_dict",
    "routing_context_for",
    "select_model_role",
]

RouteTier = Literal["trivial", "standard", "complex"]
PRIMARY_ROLE = "primary"

_FAST_ROLE_CANDIDATES: tuple[str, ...] = ("researcher", "sub_agent", "fast", "cheap")
_STRONG_ROLE_CANDIDATES: tuple[str, ...] = ("escalate", "strong", "stronger", "expert")
_PRIMARY_ALIASES: frozenset[str] = frozenset({"primary", "main", "default", "root"})


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


def _norm_role(value: Any) -> str:
    return str(value or "").strip().lower()


def _norm_risk(value: Any) -> str:
    text = _norm_role(value).replace("-", "_")
    if text in ("high", "critical", "severe", "high_risk"):
        return "high"
    if text in ("medium", "moderate"):
        return "medium"
    return "low"


def _norm_complexity(value: Any) -> str:
    text = _norm_role(value).replace("-", "_")
    if text in ("trivial", "exploration", "explore", "simple", "fast", "lookup"):
        return "trivial"
    if text in ("complex", "hard", "advanced", "high", "high_risk"):
        return "complex"
    return "standard"


def _role_lookup(configured_roles: Iterable[str] | Mapping[str, Any] | None) -> dict[str, str]:
    if configured_roles is None:
        return {}
    if isinstance(configured_roles, Mapping):
        raw_iter = configured_roles.keys()
    else:
        raw_iter = configured_roles
    lookup: dict[str, str] = {}
    for item in raw_iter:
        text = str(item or "").strip()
        if text:
            lookup.setdefault(text.lower(), text)
    return lookup


def _norm_preferred(preferred_models: Mapping[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(preferred_models, Mapping):
        return out
    for key, value in preferred_models.items():
        k = str(key or "").strip().lower().replace("-", "_")
        v = str(value or "").strip()
        if k and v:
            out[k] = v
    return out


def _resolve_role_value(
    value: Any,
    lookup: Mapping[str, str],
    role_models: Mapping[str, str] | None = None,
) -> tuple[str | None, str]:
    """Resolve a preferred-model value to ``(configured_role, model_hint)``.

    ``primary`` resolves to the primary role; a value naming a configured role
    selects that role; a value matching a role's model name selects that role
    and records the model hint; anything else is treated as an opaque model
    hint for the primary role.
    """
    text = str(value or "").strip()
    if not text:
        return None, ""
    lowered = text.lower()
    if lowered in _PRIMARY_ALIASES:
        return PRIMARY_ROLE, ""
    if lowered in lookup:
        return lookup[lowered], ""
    if lowered in _STRONG_ROLE_CANDIDATES or lowered in _FAST_ROLE_CANDIDATES:
        # Known role alias that is not configured — do not pass it off as a
        # model name hint; callers fall back to primary / default candidates.
        return None, ""
    if role_models:
        for role, model in role_models.items():
            if str(model or "").strip().lower() == lowered:
                return lookup.get(str(role).strip().lower(), str(role).strip()), text
    return PRIMARY_ROLE, text


# ---------------------------------------------------------------------------
# Route decision
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RouteDecision:
    """Deterministic model-role routing decision for one turn."""

    tier: str = "standard"
    complexity: str = "standard"
    risk_level: str = "low"
    selected_role: str = PRIMARY_ROLE
    reason: str = ""
    enabled: bool = True
    pass_through: bool = False
    model_hint: str = ""
    preferred_role: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "complexity": self.complexity,
            "risk_level": self.risk_level,
            "selected_role": self.selected_role,
            "reason": self.reason,
            "enabled": bool(self.enabled),
            "pass_through": bool(self.pass_through),
            "model_hint": self.model_hint,
            "preferred_role": self.preferred_role,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> RouteDecision:
        if not isinstance(data, Mapping):
            return cls()
        return cls(
            tier=str(data.get("tier") or "standard"),
            complexity=str(data.get("complexity") or data.get("tier") or "standard"),
            risk_level=str(data.get("risk_level") or "low"),
            selected_role=str(data.get("selected_role") or PRIMARY_ROLE),
            reason=str(data.get("reason") or ""),
            enabled=bool(data.get("enabled", True)),
            pass_through=bool(data.get("pass_through", False)),
            model_hint=str(data.get("model_hint") or ""),
            preferred_role=str(data.get("preferred_role") or ""),
        )


def select_model_role(
    profile: Any | None = None,
    *,
    prompt: str | None = None,
    work_dir: str | Path | None = None,
    complexity: str | None = None,
    risk_level: str | None = None,
    preferred_models: Mapping[str, str] | None = None,
    configured_roles: Iterable[str] | Mapping[str, Any] | None = None,
    role_models: Mapping[str, str] | None = None,
    provider_count: int | None = None,
    enabled: bool = True,
) -> RouteDecision:
    """Map a task profile onto a configured model role (deterministic, no LLM).

    ``provider_count`` <= 1 (or no configured roles / no provider context)
    always yields a pass-through decision so single-model setups are unchanged.
    """
    try:
        raw_complexity = complexity
        raw_risk = risk_level
        if isinstance(profile, str) and raw_complexity is None:
            raw_complexity = profile
        elif isinstance(profile, Mapping):
            raw_complexity = raw_complexity or profile.get("complexity") or profile.get("tier")
            raw_risk = raw_risk or profile.get("risk_level")
        elif profile is not None:
            raw_complexity = raw_complexity or getattr(profile, "complexity", None)
            raw_risk = raw_risk or getattr(profile, "risk_level", None)
        if raw_complexity is None and prompt:
            try:
                from kimi_cli.soul.task_plan import classify_task_profile

                classified = classify_task_profile(prompt, work_dir)
                raw_complexity = classified.complexity
                if raw_risk is None:
                    raw_risk = classified.risk_level
            except Exception:
                raw_complexity = "standard"

        complexity_label = _norm_complexity(raw_complexity)
        risk = _norm_risk(raw_risk)
        tier: str = "complex" if (complexity_label == "complex" or risk == "high") else complexity_label
        lookup = _role_lookup(configured_roles)
        preferred = _norm_preferred(preferred_models)
        roles_count = len(lookup)
        if provider_count is None:
            # Without an explicit count, configured roles are the only signal:
            # no configured roles means a single-provider setup.
            provider_count = 1 + roles_count
        try:
            provider_count_int = int(provider_count)
        except (TypeError, ValueError):
            provider_count_int = 1 + roles_count

        if not enabled:
            return RouteDecision(
                tier=tier,
                complexity=complexity_label,
                risk_level=risk,
                selected_role=PRIMARY_ROLE,
                reason="routing disabled by config (routing_enabled=false); pass-through",
                enabled=False,
                pass_through=True,
            )
        if provider_count_int <= 1:
            return RouteDecision(
                tier=tier,
                complexity=complexity_label,
                risk_level=risk,
                selected_role=PRIMARY_ROLE,
                reason="single provider configured; routing pass-through",
                enabled=True,
                pass_through=True,
            )

        selected_role = PRIMARY_ROLE
        model_hint = ""
        preferred_role = ""
        reason = "standard tier uses primary role"

        if tier == "complex":
            preferred_value = ""
            preferred_key = ""
            for key in ("high_risk", "complex", "strong", "escalate"):
                if preferred.get(key):
                    preferred_value = preferred[key]
                    preferred_key = key
                    break
            if preferred_value:
                preferred_role = preferred_value
                resolved_role, hint = _resolve_role_value(
                    preferred_value, lookup, role_models
                )
                if resolved_role and (resolved_role == PRIMARY_ROLE or resolved_role.lower() in lookup):
                    selected_role = resolved_role
                    model_hint = hint
                    reason = (
                        f"{tier} tier mapped via routing.preferred_models.{preferred_key} "
                        f"to role '{selected_role}'"
                    )
                else:
                    selected_role = PRIMARY_ROLE
                    reason = "preferred strong role not configured; using primary"
            else:
                strong_role = next(
                    (lookup[name] for name in _STRONG_ROLE_CANDIDATES if name in lookup),
                    "",
                )
                if strong_role:
                    selected_role = strong_role
                    reason = f"{tier} tier uses configured strong role '{strong_role}'"
                else:
                    selected_role = PRIMARY_ROLE
                    reason = (
                        "complex/high-risk tier has no dedicated strong role configured; "
                        "using primary"
                    )
        elif tier == "trivial":
            preferred_value = ""
            preferred_key = ""
            for key in ("trivial", "exploration", "explore", "fast", "cheap"):
                if preferred.get(key):
                    preferred_value = preferred[key]
                    preferred_key = key
                    break
            resolved_preferred = False
            if preferred_value:
                preferred_role = preferred_value
                resolved_role, hint = _resolve_role_value(
                    preferred_value, lookup, role_models
                )
                if resolved_role and (
                    resolved_role == PRIMARY_ROLE or resolved_role.lower() in lookup
                ):
                    selected_role = resolved_role
                    model_hint = hint
                    resolved_preferred = True
                    reason = (
                        f"{tier} tier mapped via routing.preferred_models.{preferred_key} "
                        f"to role '{selected_role}'"
                    )
            if not resolved_preferred:
                fast_role = next(
                    (lookup[name] for name in _FAST_ROLE_CANDIDATES if name in lookup),
                    "",
                )
                if fast_role:
                    selected_role = fast_role
                    reason = f"{tier} tier uses fast/cheap role '{fast_role}'"
                elif preferred_value:
                    selected_role = PRIMARY_ROLE
                    reason = (
                        f"preferred trivial role '{preferred_value}' not configured; "
                        "using primary"
                    )
                else:
                    selected_role = PRIMARY_ROLE
                    reason = "trivial/exploration tier has no fast role configured; using primary"
        else:
            if preferred.get("standard"):
                preferred_value = preferred["standard"]
                preferred_role = preferred_value
                resolved_role, hint = _resolve_role_value(
                    preferred_value, lookup, role_models
                )
                if resolved_role and (
                    resolved_role == PRIMARY_ROLE or resolved_role.lower() in lookup
                ):
                    selected_role = resolved_role
                    model_hint = hint
                    reason = (
                        "standard tier mapped via routing.preferred_models.standard "
                        f"to role '{selected_role}'"
                    )
                else:
                    selected_role = PRIMARY_ROLE
                    reason = (
                        f"preferred standard role '{preferred_value}' not configured; "
                        "using primary"
                    )
            else:
                selected_role = PRIMARY_ROLE
                reason = "standard tier uses primary role"

        return RouteDecision(
            tier=tier,
            complexity=complexity_label,
            risk_level=risk,
            selected_role=selected_role,
            reason=reason,
            enabled=True,
            pass_through=False,
            model_hint=model_hint,
            preferred_role=preferred_role,
        )
    except Exception as exc:  # noqa: BLE001 — routing must never break a turn
        return RouteDecision(
            tier="standard",
            complexity="standard",
            risk_level="low",
            selected_role=PRIMARY_ROLE,
            reason=f"routing error ({type(exc).__name__}); using primary pass-through",
            enabled=False,
            pass_through=True,
        )


# ---------------------------------------------------------------------------
# Routing context (repo policy + configured roles)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class RoutingContext:
    """Configured model roles + repo routing policy for one workspace."""

    configured_roles: list[str] = field(default_factory=list)
    provider_count: int = 1
    preferred_models: dict[str, str] = field(default_factory=dict)
    role_models: dict[str, str] = field(default_factory=dict)
    main_provider: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_roles": list(self.configured_roles),
            "provider_count": int(self.provider_count),
            "preferred_models": dict(self.preferred_models),
            "role_models": dict(self.role_models),
        }


def _provider_identity_safe(provider: Any) -> tuple[str, str, str] | None:
    if not isinstance(provider, Mapping):
        return None
    try:
        from kimix.utils.config import provider_identity

        ident = provider_identity(provider)
    except Exception:
        endpoint = str(
            provider.get("url") or provider.get("base_url") or ""
        ).strip().rstrip("/").lower()
        ident = (
            str(provider.get("type") or "").strip().lower(),
            str(provider.get("model") or "").strip(),
            endpoint,
        )
    if ident == ("", "", ""):
        return None
    return ident


def routing_context_for(
    work_dir: str | Path | None = None,
    *,
    main_provider: Mapping[str, Any] | None = None,
) -> RoutingContext:
    """Collect routing policy + configured sub-provider roles (failure-isolated).

    Reads ``routing.preferred_models`` from ``<work_dir>/.kimix/config.json``
    via :func:`kimi_cli.repo.policy.load_repo_policy` and the configured
    sub-provider roles from the process-wide kimix registry.  When kimix is not
    available (plain kimi-cli install) this degrades to a single-provider
    pass-through context.
    """
    preferred: dict[str, str] = {}
    try:
        from kimi_cli.repo.policy import load_repo_policy

        policy = load_repo_policy(work_dir)
        preferred = dict(policy.routing.preferred_models or {})
    except Exception:
        preferred = {}

    roles: list[str] = []
    role_models: dict[str, str] = {}
    main_dict: dict[str, Any] | None = (
        dict(main_provider) if isinstance(main_provider, Mapping) else None
    )
    subs: list[Any] = []
    try:
        import kimix.base as base

        if main_dict is None and isinstance(getattr(base, "_default_provider", None), Mapping):
            main_dict = dict(base._default_provider)
        raw_subs = getattr(base, "_default_sub_providers", None)
        if isinstance(raw_subs, (list, tuple)):
            subs = list(raw_subs)
    except Exception:
        subs = []

    for entry in subs:
        if not isinstance(entry, Mapping):
            continue
        role = str(entry.get("role") or "sub_agent").strip()
        if not role:
            continue
        # The backup role is reserved for transport failover, never routing.
        if role.lower() == "backup":
            continue
        if role not in roles:
            roles.append(role)
        model_name = str(entry.get("model") or "").strip()
        if model_name and role not in role_models:
            role_models[role] = model_name

    identities: set[tuple[str, str, str]] = set()
    for candidate in (main_dict, *subs):
        ident = _provider_identity_safe(candidate)
        if ident is not None:
            identities.add(ident)
    provider_count = max(1, len(identities)) if identities else 1
    if main_dict is None and not subs:
        provider_count = 1
    return RoutingContext(
        configured_roles=roles,
        provider_count=provider_count,
        preferred_models=preferred,
        role_models=role_models,
        main_provider=main_dict,
    )


def configured_role_names(work_dir: str | Path | None = None) -> list[str]:
    """Return the configured (non-backup) sub-provider role names."""
    return routing_context_for(work_dir).configured_roles


def resolve_role_provider_dict(
    role: str,
    *,
    main_provider: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return the explicitly configured sub-provider dict for *role*, if any.

    ``primary``/``main`` deliberately returns ``None``: callers keep the
    existing primary LLM instead of rebuilding it.
    """
    try:
        role_norm = _norm_role(role)
        if not role_norm or role_norm in _PRIMARY_ALIASES:
            return None
        import kimix.base as base

        provider = base.get_default_sub_provider(role.strip())
        if isinstance(provider, Mapping) and provider.get("type") and provider.get("model"):
            return dict(provider)
        raw_subs = getattr(base, "_default_sub_providers", None)
        if isinstance(raw_subs, (list, tuple)):
            for entry in raw_subs:
                if not isinstance(entry, Mapping):
                    continue
                entry_role = _norm_role(entry.get("role") or "sub_agent")
                if entry_role == role_norm and entry.get("type") and entry.get("model"):
                    return dict(entry)
        return None
    except Exception:
        return None


def build_role_llm(
    role: str,
    runtime: Any,
    *,
    session_id: str | None = None,
    main_provider: Mapping[str, Any] | None = None,
) -> Any | None:
    """Build a fresh ``LLM`` for a configured sub-provider *role*.

    Mirrors the backup failover builder in ``kimix.utils.prompting`` but never
    mutates the session/config.  Returns ``None`` for ``primary``, for an
    unconfigured role, or when anything fails (caller falls back to primary).
    """
    try:
        role_norm = _norm_role(role)
        if not role_norm or role_norm in _PRIMARY_ALIASES:
            return None
        provider_dict = resolve_role_provider_dict(role, main_provider=main_provider)
        if not isinstance(provider_dict, dict):
            return None
        import kimix.base as base
        from kimix.utils.config import _create_config  # type: ignore[attr-defined]
        from kimi_cli.llm import create_llm

        cfg, _ = _create_config(provider_dict)
        if (
            cfg is None
            or getattr(cfg, "model", None) is None
            or getattr(cfg, "provider", None) is None
        ):
            return None
        session = getattr(runtime, "session", None)
        sid = session_id if session_id is not None else getattr(session, "id", None)
        return create_llm(
            cfg.provider,
            cfg.model,
            session_id=sid,
            thinking=getattr(base, "_default_thinking", None),
            oauth=getattr(runtime, "oauth", None),
            max_tokens=getattr(cfg, "max_tokens", None),
            temperature=getattr(cfg, "temperature", None),
            top_p=getattr(cfg, "top_p", None),
            top_k=getattr(cfg, "top_k", None),
            thinking_effort=getattr(cfg, "thinking_effort", None),
            opencode=getattr(cfg, "opencode", False) is True,
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Ledger / wire observability
# ---------------------------------------------------------------------------


def _resolve_ledger(ledger: Any | None, session: Any | None) -> Any | None:
    if ledger is not None:
        # Accept a soul-like container as a convenience (its token ledger).
        if not (
            callable(getattr(ledger, "record_routing_decision", None))
            or getattr(ledger, "path", None) is not None
        ):
            nested = getattr(ledger, "_token_ledger", None) or getattr(
                ledger, "token_ledger", None
            )
            if nested is not None and nested is not ledger:
                return nested
        return ledger
    if session is None:
        return None
    try:
        from kimi_cli.soul.token_ledger import ledger_from_session

        return ledger_from_session(session)
    except Exception:
        return None


def _write_decision_record(ledger: Any | None, record: dict[str, Any]) -> dict[str, Any]:
    if ledger is not None:
        recorder = getattr(ledger, "record_routing_decision", None)
        if callable(recorder):
            try:
                result = recorder(record)
                if isinstance(result, Mapping):
                    return dict(result)
                return record
            except Exception:
                pass
        try:
            path_raw = getattr(ledger, "path", None)
            path = Path(path_raw) if path_raw is not None else None
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("ab") as handle:
                    handle.write(orjson.dumps(record) + b"\n")
        except Exception:
            pass
    return record


def maybe_record_routing_decision(
    ledger: Any | None = None,
    decision: RouteDecision | Mapping[str, Any] | None = None,
    *,
    session: Any | None = None,
    turn_id: str | None = None,
    prompt: str = "",
    work_dir: str | Path | None = None,
    profile: Any | None = None,
    preferred_models: Mapping[str, str] | None = None,
    configured_roles: Iterable[str] | Mapping[str, Any] | None = None,
    provider_count: int | None = None,
    enabled: bool = True,
) -> dict[str, Any] | None:
    """Persist a routing decision record in ``token_ledger.jsonl`` (guarded).

    When *decision* is omitted, computes one from *profile* (or *prompt* via
    :func:`classify_task_profile`) and the workspace routing context.  Never
    raises; returns the record written (or built when no ledger is available).
    """
    try:
        if decision is None:
            if profile is None and prompt:
                try:
                    from kimi_cli.soul.task_plan import classify_task_profile

                    profile = classify_task_profile(prompt, work_dir)
                except Exception:
                    profile = None
            if preferred_models is None or configured_roles is None or provider_count is None:
                ctx = routing_context_for(work_dir)
                if preferred_models is None:
                    preferred_models = ctx.preferred_models
                if configured_roles is None:
                    configured_roles = ctx.configured_roles
                if provider_count is None:
                    provider_count = ctx.provider_count
            decision = select_model_role(
                profile,
                prompt=prompt or None,
                work_dir=work_dir,
                preferred_models=preferred_models,
                configured_roles=configured_roles,
                provider_count=provider_count,
                enabled=enabled,
            )
        if isinstance(decision, RouteDecision):
            decision_data = decision.to_dict()
        elif isinstance(decision, Mapping):
            decision_data = RouteDecision.from_dict(decision).to_dict()
        else:
            decision_data = RouteDecision().to_dict()
        record: dict[str, Any] = {
            "kind": "_routing_decision",
            "record_id": uuid.uuid4().hex,
            "ts": time.time(),
            "event": "route",
            "turn_id": turn_id or "",
            "tier": decision_data.get("tier", "standard"),
            "complexity": decision_data.get("complexity", "standard"),
            "risk_level": decision_data.get("risk_level", "low"),
            "selected_role": decision_data.get("selected_role", PRIMARY_ROLE),
            "reason": decision_data.get("reason", ""),
            "enabled": bool(decision_data.get("enabled", True)),
            "pass_through": bool(decision_data.get("pass_through", False)),
            "model_hint": decision_data.get("model_hint", ""),
            "preferred_role": decision_data.get("preferred_role", ""),
        }
        if prompt:
            record["prompt_chars"] = len(str(prompt))
        resolved = _resolve_ledger(ledger, session)
        return _write_decision_record(resolved, record)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Evidence-based capability escalation
# ---------------------------------------------------------------------------


def _store_snapshot(store: Any | None) -> dict[str, Any]:
    """Extract a compact, deterministic view from a WorkingStateStore."""
    if store is None:
        return {}
    try:
        if isinstance(store, Mapping):
            data = dict(store)
        else:
            to_dict = getattr(store, "to_dict", None)
            if callable(to_dict):
                data = dict(to_dict() or {})
            else:
                data = {}
                changed = getattr(store, "changed_files", None)
                if isinstance(changed, Mapping):
                    data["changed_files"] = {
                        str(k): dict(v) if isinstance(v, Mapping) else v
                        for k, v in changed.items()
                    }
                elif isinstance(changed, (list, tuple, set)):
                    data["changed_files"] = {str(item): {} for item in changed}
                for key in ("blockers", "checks", "facts_confirmed"):
                    value = getattr(store, key, None)
                    if isinstance(value, (list, tuple)):
                        data[key] = list(value)
        summary = ""
        handoff = getattr(store, "handoff_summary", None)
        if callable(handoff):
            try:
                summary = str(handoff(max_tokens=220) or "")
            except Exception:
                summary = ""
        if not summary:
            render_compact = getattr(store, "render_compact", None)
            if callable(render_compact):
                try:
                    summary = str(render_compact(max_tokens=220) or "")
                except Exception:
                    summary = ""
        changed_raw = data.get("changed_files")
        changed_files: list[str] = []
        if isinstance(changed_raw, Mapping):
            changed_files = [str(k) for k in changed_raw]
        elif isinstance(changed_raw, (list, tuple, set)):
            changed_files = [str(k) for k in changed_raw]
        blockers_raw = data.get("blockers") or []
        blockers: list[str] = []
        for item in blockers_raw if isinstance(blockers_raw, (list, tuple)) else []:
            if isinstance(item, Mapping):
                text = str(item.get("text") or "").strip()
            else:
                text = str(item or "").strip()
            if text:
                blockers.append(text)
        path_raw = getattr(store, "path", None)
        path_text = str(path_raw) if path_raw is not None else None
        return {
            "working_state_summary": summary,
            "working_state_path": path_text,
            "changed_files": sorted(changed_files),
            "blockers": blockers[:8],
        }
    except Exception:
        return {}


def _failure_snapshot(failure_analysis: Any | None) -> dict[str, Any]:
    if failure_analysis is None:
        return {
            "failure_class": "",
            "failure_signature": "",
            "failure_summary": "",
            "evidence_refs": [],
            "failure": None,
        }
    try:
        if isinstance(failure_analysis, Mapping):
            data = dict(failure_analysis)
        else:
            to_dict = getattr(failure_analysis, "to_dict", None)
            data = dict(to_dict() or {}) if callable(to_dict) else {}
        failure_class = str(
            data.get("failure_class")
            or getattr(failure_analysis, "failure_class", "")
            or ""
        )
        signature = str(
            data.get("signature") or getattr(failure_analysis, "signature", "") or ""
        )
        summary = str(
            data.get("summary") or getattr(failure_analysis, "summary", "") or ""
        )
        render = getattr(failure_analysis, "render", None)
        if not summary and callable(render):
            try:
                summary = str(render() or "")
            except Exception:
                summary = ""
        if not summary and isinstance(failure_analysis, str):
            summary = failure_analysis
        refs: list[str] = []
        culprit = data.get("culprit")
        if isinstance(culprit, Mapping) and culprit.get("path"):
            line = culprit.get("line")
            refs.append(f"{culprit.get('path')}:{line}" if line else str(culprit.get("path")))
        for item in data.get("diagnostics") or []:
            if not isinstance(item, Mapping) or not item.get("path"):
                continue
            line = item.get("line")
            loc = f"{item.get('path')}:{line}" if line else str(item.get("path"))
            if loc not in refs:
                refs.append(loc)
        for name in data.get("test_names") or []:
            if name and str(name) not in refs:
                refs.append(str(name))
        for signal in data.get("environment_signals") or []:
            marker = f"env:{signal}"
            if marker not in refs:
                refs.append(marker)
        return {
            "failure_class": failure_class,
            "failure_signature": signature,
            "failure_summary": summary[:600],
            "evidence_refs": refs[:10],
            "failure": data or None,
        }
    except Exception:
        return {
            "failure_class": "",
            "failure_signature": "",
            "failure_summary": "",
            "evidence_refs": [],
            "failure": None,
        }


def build_escalation_context(
    *,
    working_state_store: Any | None = None,
    failure_analysis: Any | None = None,
    failure_history: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Build the preserved-context summary handed to the escalated model.

    The full ``WorkingStateStore`` stays untouched on disk and in memory; this
    records its compact summary, changed files and blockers alongside the
    ``FailureAnalysis`` summary/evidence so the stronger model resumes without
    losing evidence.
    """
    state = _store_snapshot(working_state_store)
    failure = _failure_snapshot(failure_analysis)
    history_items: list[str] = []
    for item in list(failure_history or [])[-8:]:
        if isinstance(item, Mapping):
            text = str(item.get("summary") or item.get("failure_class") or "").strip()
        else:
            text = str(getattr(item, "summary", "") or item or "").strip()
        if text:
            history_items.append(text[:200])
    context: dict[str, Any] = {}
    context.update(state)
    context.update(failure)
    context["failure_history"] = history_items
    context.setdefault("working_state_summary", "")
    context.setdefault("changed_files", [])
    context.setdefault("blockers", [])
    context.setdefault("evidence_refs", [])
    return context


@dataclass(slots=True)
class EscalationDecision:
    """Deterministic capability-escalation decision for one failure."""

    escalate: bool = False
    from_role: str = PRIMARY_ROLE
    to_role: str = ""
    reason: str = ""
    trigger: str = ""
    distinct_strategies: int = 0
    failure_class: str = ""
    risk_level: str = "low"
    escalations_used: int = 0
    max_escalations: int = 1
    preserved_context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "escalate": bool(self.escalate),
            "from_role": self.from_role,
            "to_role": self.to_role,
            "reason": self.reason,
            "trigger": self.trigger,
            "distinct_strategies": int(self.distinct_strategies),
            "failure_class": self.failure_class,
            "risk_level": self.risk_level,
            "escalations_used": int(self.escalations_used),
            "max_escalations": int(self.max_escalations),
            "preserved_context": dict(self.preserved_context),
        }


def _resolve_escalation_role(
    current_role: str,
    configured_roles: Iterable[str] | Mapping[str, Any] | None,
    preferred_models: Mapping[str, str] | None,
    *,
    escalate_role: str | None = None,
    role_models: Mapping[str, str] | None = None,
) -> str:
    lookup = _role_lookup(configured_roles)
    current_norm = _norm_role(current_role) or PRIMARY_ROLE

    def _accept(candidate: str) -> str:
        text = str(candidate or "").strip()
        if not text:
            return ""
        lowered = text.lower()
        if lowered in _PRIMARY_ALIASES:
            return PRIMARY_ROLE
        if lowered in lookup:
            return lookup[lowered]
        return ""

    if escalate_role:
        accepted = _accept(escalate_role)
        if accepted:
            return accepted

    preferred = _norm_preferred(preferred_models)
    for key in ("escalate", "escalation", "strong", "high_risk", "complex"):
        value = preferred.get(key)
        if not value:
            continue
        resolved, _hint = _resolve_role_value(value, lookup, role_models)
        accepted = _accept(resolved or value)
        if accepted and accepted.lower() != current_norm:
            return accepted

    for name in _STRONG_ROLE_CANDIDATES:
        if name in lookup and name != current_norm:
            return lookup[name]

    if current_norm != PRIMARY_ROLE:
        return PRIMARY_ROLE
    return ""


def render_escalation_context(
    decision: EscalationDecision | Mapping[str, Any],
    context: Mapping[str, Any] | None = None,
) -> str:
    """Render a compact escalation notice preserving state + failure evidence."""
    if isinstance(decision, EscalationDecision):
        data = decision.to_dict()
        ctx_data = dict(decision.preserved_context)
    else:
        data = dict(decision)
        ctx_data = dict(context if context is not None else data.get("preserved_context") or {})
    if context is not None:
        ctx_data = dict(context)
    lines = [
        "[capability-escalation] "
        f"Escalating model role: {data.get('from_role', PRIMARY_ROLE)} -> "
        f"{data.get('to_role', '') or 'stronger'} "
        f"(trigger={data.get('trigger', '') or 'unknown'}, "
        f"risk={data.get('risk_level', 'low')}, "
        f"distinct_strategies={data.get('distinct_strategies', 0)})."
    ]
    reason = str(data.get("reason") or "").strip()
    if reason:
        lines.append(f"Reason: {reason}")
    failure_class = str(ctx_data.get("failure_class") or data.get("failure_class") or "")
    failure_summary = str(ctx_data.get("failure_summary") or "").strip()
    if failure_class or failure_summary:
        lines.append(
            "Failure: "
            + (f"[{failure_class}] " if failure_class else "")
            + (failure_summary or "(no summary)")
        )
    refs = [str(r) for r in (ctx_data.get("evidence_refs") or []) if str(r).strip()]
    if refs:
        lines.append("Evidence: " + "; ".join(refs[:10]))
    working_summary = str(ctx_data.get("working_state_summary") or "").strip()
    if working_summary:
        lines.append("Working state:")
        lines.append(working_summary[:1500])
    changed = [str(p) for p in (ctx_data.get("changed_files") or []) if str(p).strip()]
    if changed:
        lines.append("Changed files: " + ", ".join(changed[:12]))
    return "\n".join(lines)


def evaluate_capability_escalation(
    *,
    current_role: str = PRIMARY_ROLE,
    risk_level: str = "low",
    distinct_strategies: int = 0,
    failure_classes: Sequence[str] | None = None,
    escalations_used: int = 0,
    max_escalations: int = 1,
    configured_roles: Iterable[str] | Mapping[str, Any] | None = None,
    preferred_models: Mapping[str, str] | None = None,
    escalate_role: str | None = None,
    role_models: Mapping[str, str] | None = None,
    enabled: bool = True,
    min_distinct_strategies: int = 2,
    allowed_failure_classes: Sequence[str] = (
        "implementation_bug",
        "verification",
    ),
    working_state_store: Any | None = None,
    failure_analysis: Any | None = None,
    failure_history: Sequence[Any] | None = None,
) -> EscalationDecision:
    """Decide whether a weaker/failing role should escalate (max once/turn).

    Transport/availability failover is intentionally NOT handled here: that
    remains the backup-provider rotation in ``kimix.utils.prompting``.
    """
    try:
        current = str(current_role or PRIMARY_ROLE).strip() or PRIMARY_ROLE
        risk = _norm_risk(risk_level)
        classes = [str(c) for c in (failure_classes or []) if str(c or "").strip()]
        last_class = classes[-1] if classes else ""
        used = max(0, int(escalations_used or 0))
        max_allowed = max(1, min(1, int(max_escalations or 1)))
        try:
            distinct = max(0, int(distinct_strategies or 0))
        except (TypeError, ValueError):
            distinct = 0
        if not enabled:
            return EscalationDecision(
                escalate=False,
                from_role=current,
                reason="capability escalation disabled by config",
                trigger="disabled",
                distinct_strategies=distinct,
                failure_class=last_class,
                risk_level=risk,
                escalations_used=used,
                max_escalations=max_allowed,
            )
        if used >= max_allowed:
            return EscalationDecision(
                escalate=False,
                from_role=current,
                reason=(
                    f"escalation budget exhausted ({used}/{max_allowed} per turn); "
                    "no further capability escalation this turn"
                ),
                trigger="bounded",
                distinct_strategies=distinct,
                failure_class=last_class,
                risk_level=risk,
                escalations_used=used,
                max_escalations=max_allowed,
            )

        allowed = {str(c) for c in allowed_failure_classes}
        classes_relevant = (not classes) or any(c in allowed for c in classes)
        distinct_ok = distinct >= max(1, int(min_distinct_strategies or 2)) and classes_relevant
        high_risk = risk == "high"
        if not distinct_ok and not high_risk:
            return EscalationDecision(
                escalate=False,
                from_role=current,
                reason=(
                    "no escalation trigger: fewer than "
                    f"{max(1, int(min_distinct_strategies or 2))} distinct "
                    "implementation_bug/verification strategies and risk is not high"
                ),
                trigger="none",
                distinct_strategies=distinct,
                failure_class=last_class,
                risk_level=risk,
                escalations_used=used,
                max_escalations=max_allowed,
            )

        target = _resolve_escalation_role(
            current,
            configured_roles,
            preferred_models,
            escalate_role=escalate_role,
            role_models=role_models,
        )
        if not target or target.lower() == current.lower():
            return EscalationDecision(
                escalate=False,
                from_role=current,
                reason="no stronger escalation role configured (already on strongest available role)",
                trigger="no_target",
                distinct_strategies=distinct,
                failure_class=last_class,
                risk_level=risk,
                escalations_used=used,
                max_escalations=max_allowed,
            )

        trigger = "high_risk" if (high_risk and not distinct_ok) else (
            "distinct_strategies+high_risk" if high_risk else "distinct_strategies"
        )
        if high_risk:
            reason = (
                f"high-risk task failure ({last_class or 'failure'}); escalating "
                f"from '{current}' to '{target}'"
            )
        else:
            reason = (
                f"{distinct} distinct implementation_bug/verification strategies failed; "
                f"escalating from '{current}' to '{target}' instead of burning weaker-model retries"
            )
        context = build_escalation_context(
            working_state_store=working_state_store,
            failure_analysis=failure_analysis,
            failure_history=failure_history,
        )
        if last_class and not context.get("failure_class"):
            context["failure_class"] = last_class
        return EscalationDecision(
            escalate=True,
            from_role=current,
            to_role=target,
            reason=reason,
            trigger=trigger,
            distinct_strategies=distinct,
            failure_class=last_class,
            risk_level=risk,
            escalations_used=used,
            max_escalations=max_allowed,
            preserved_context=context,
        )
    except Exception as exc:  # noqa: BLE001 — escalation analysis must never break a turn
        return EscalationDecision(
            escalate=False,
            from_role=str(current_role or PRIMARY_ROLE),
            reason=f"escalation evaluation error ({type(exc).__name__}); staying on current role",
            trigger="error",
        )


class CapabilityEscalationController:
    """Per-turn escalation budget enforcing at most one escalation per turn."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        max_per_turn: int = 1,
        min_distinct_strategies: int = 2,
        allowed_failure_classes: Sequence[str] = (
            "implementation_bug",
            "verification",
        ),
    ) -> None:
        self._enabled = bool(enabled)
        self._max_per_turn = max(1, min(1, int(max_per_turn or 1)))
        self._min_distinct = max(1, int(min_distinct_strategies or 2))
        self._allowed = tuple(allowed_failure_classes)
        self._turn_id = ""
        self._used = 0
        self._history: list[dict[str, Any]] = []

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def max_per_turn(self) -> int:
        return self._max_per_turn

    @property
    def escalations_used(self) -> int:
        return self._used

    @property
    def history(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._history]

    def begin_turn(self, turn_id: str = "") -> None:
        self._turn_id = str(turn_id or "")
        self._used = 0
        self._history = []

    def evaluate(
        self,
        *,
        current_role: str = PRIMARY_ROLE,
        risk_level: str = "low",
        distinct_strategies: int = 0,
        failure_classes: Sequence[str] | None = None,
        configured_roles: Iterable[str] | Mapping[str, Any] | None = None,
        preferred_models: Mapping[str, str] | None = None,
        escalate_role: str | None = None,
        role_models: Mapping[str, str] | None = None,
        working_state_store: Any | None = None,
        failure_analysis: Any | None = None,
        failure_history: Sequence[Any] | None = None,
        record: bool = True,
    ) -> EscalationDecision:
        decision = evaluate_capability_escalation(
            current_role=current_role,
            risk_level=risk_level,
            distinct_strategies=distinct_strategies,
            failure_classes=failure_classes,
            escalations_used=self._used,
            max_escalations=self._max_per_turn,
            configured_roles=configured_roles,
            preferred_models=preferred_models,
            escalate_role=escalate_role,
            role_models=role_models,
            enabled=self._enabled,
            min_distinct_strategies=self._min_distinct,
            allowed_failure_classes=self._allowed,
            working_state_store=working_state_store,
            failure_analysis=failure_analysis,
            failure_history=failure_history,
        )
        if decision.escalate and record:
            self._used += 1
            self._history.append(decision.to_dict())
        return decision


def maybe_record_capability_escalation(
    ledger: Any | None = None,
    decision: EscalationDecision | Mapping[str, Any] | None = None,
    *,
    session: Any | None = None,
    turn_id: str | None = None,
    applied: bool = True,
    context: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Append a capability-escalation record with ``call_kind="escalated"``."""
    try:
        if isinstance(decision, EscalationDecision):
            data = decision.to_dict()
        elif isinstance(decision, Mapping):
            data = dict(decision)
        else:
            data = EscalationDecision().to_dict()
        preserved = dict(context if context is not None else (data.get("preserved_context") or {}))
        record: dict[str, Any] = {
            "kind": "_routing_decision",
            "record_id": uuid.uuid4().hex,
            "ts": time.time(),
            "event": "capability_escalation",
            "call_kind": "escalated",
            "turn_id": turn_id or "",
            "from_role": data.get("from_role", PRIMARY_ROLE),
            "to_role": data.get("to_role", ""),
            "selected_role": data.get("to_role", ""),
            "reason": data.get("reason", ""),
            "trigger": data.get("trigger", ""),
            "tier": "complex",
            "risk_level": data.get("risk_level", "low"),
            "distinct_strategies": int(data.get("distinct_strategies", 0) or 0),
            "failure_class": data.get("failure_class", ""),
            "escalations_used": int(data.get("escalations_used", 0) or 0),
            "max_escalations": int(data.get("max_escalations", 1) or 1),
            "applied": bool(applied),
            "preserved_context": preserved,
        }
        resolved = _resolve_ledger(ledger, session)
        return _write_decision_record(resolved, record)
    except Exception:
        return None
