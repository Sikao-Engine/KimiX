"""Evidence-gated adaptive retry and timely escalation (Phase 4 Part B).

Tracks ``(failure_class, failure_signature, strategy_fingerprint)`` per turn:

* Repeating the same failing test/command without any intervening edit or a
  changed diagnostic hypothesis (identical strategy fingerprint) produces a
  targeted *recovery directive* requiring a new hypothesis or narrower
  isolation.
* After ``failure_retry_max_strategies`` distinct failed strategies (default
  3, from :class:`LoopControl`), or an unresolvable environment / budget
  blocker, a structured :class:`BlockerReport` is emitted for escalation
  instead of a vague fallback.
* An intervening edit resets the repeated-failure streak: the fingerprint
  includes the edit generation, and :meth:`RetryPolicy.note_edit` clears the
  streak so the next failure starts a fresh hypothesis.

The module is pure/synchronous and failure-isolated.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import xxhash

from kimi_cli.soul.failure_analysis import FailureAnalysis

__all__ = [
    "BlockerReport",
    "FailureAttempt",
    "RetryDecision",
    "RetryPolicy",
    "compute_repo_state_hash",
]

RetryAction = Literal["none", "recovery_directive", "escalate_blocker"]


def _normalize_command(command: str) -> str:
    return " ".join(str(command or "").split()).lower()


def compute_repo_state_hash(
    work_dir: str | Path | None = None,
    changed_files: Sequence[str] | None = None,
    edit_artifacts: Sequence[Any] | None = None,
) -> str:
    """Cheap deterministic hash of the current repo state for flaky detection.

    Prefers Phase 4 edit artifacts (``path`` + ``after_hash``); otherwise falls
    back to ``(path, mtime_ns, size)`` stats of the changed files. Returns an
    empty string when no state can be derived.
    """
    parts: list[str] = []
    if edit_artifacts:
        for item in list(edit_artifacts)[-100:]:
            if isinstance(item, Mapping):
                parts.append(
                    f"{item.get('path', '')}:"
                    f"{item.get('after_hash') or item.get('patch_id') or ''}"
                )
            else:
                parts.append(
                    f"{getattr(item, 'path', '')}:"
                    f"{getattr(item, 'after_hash', '')}"
                )
    if not parts and changed_files:
        root: Path | None = None
        if work_dir is not None and not str(work_dir).startswith("<"):
            try:
                root = Path(str(work_dir))
            except Exception:
                root = None
        for raw in changed_files:
            text = str(raw or "")
            if not text:
                continue
            path = Path(text)
            if not path.is_absolute() and root is not None:
                path = root / path
            try:
                stat = path.stat()
                parts.append(f"{text}:{stat.st_mtime_ns}:{stat.st_size}")
            except OSError:
                parts.append(f"{text}:missing")
    if not parts:
        return ""
    return xxhash.xxh64("|".join(sorted(parts)).encode("utf-8", errors="replace")).hexdigest()[:16]


@dataclass(slots=True)
class FailureAttempt:
    """One recorded failing strategy attempt."""

    failure_class: str = "implementation_bug"
    signature: str = ""
    strategy_fingerprint: str = ""
    command: str = ""
    repo_hash: str = ""
    edit_generation: int = 0
    step_no: int | None = None
    summary: str = ""
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure_class": self.failure_class,
            "signature": self.signature,
            "strategy_fingerprint": self.strategy_fingerprint,
            "command": self.command,
            "repo_hash": self.repo_hash,
            "edit_generation": self.edit_generation,
            "step_no": self.step_no,
            "summary": self.summary,
            "ts": self.ts,
        }


@dataclass(slots=True)
class BlockerReport:
    """Structured blocker handoff / escalation record."""

    blocker_type: str
    attempted_strategies: list[dict[str, Any]] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    recommended_user_action: str = ""
    summary: str = ""
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "blocker_type": self.blocker_type,
            "attempted_strategies": list(self.attempted_strategies),
            "evidence_refs": list(self.evidence_refs),
            "recommended_user_action": self.recommended_user_action,
            "summary": self.summary,
            "created_at": self.created_at,
        }

    def render(self) -> str:
        lines = [
            f"[blocker-report] Blocker: {self.blocker_type}",
            f"Summary: {self.summary}",
        ]
        if self.attempted_strategies:
            lines.append(f"Attempted strategies ({len(self.attempted_strategies)}):")
            for attempt in self.attempted_strategies[-8:]:
                command = str(attempt.get("command") or "").strip()
                cmd_part = f" `{command[:160]}`" if command else ""
                lines.append(
                    f"- [{attempt.get('failure_class', '?')}]{cmd_part} "
                    f"{str(attempt.get('summary') or '').strip()[:200]} "
                    f"(signature {attempt.get('signature', '?')})"
                )
        if self.evidence_refs:
            lines.append("Evidence: " + "; ".join(self.evidence_refs[:8]))
        lines.append(f"Recommended user action: {self.recommended_user_action}")
        return "\n".join(lines)


@dataclass(slots=True)
class RetryDecision:
    """Result of feeding one failure into the retry policy."""

    action: RetryAction = "none"
    directive: str | None = None
    blocker_report: BlockerReport | None = None
    repeated: bool = False
    distinct_strategies: int = 0
    failure_class: str = ""
    signature: str = ""

    @property
    def should_inject(self) -> bool:
        return bool(self.directive) or self.blocker_report is not None


class RetryPolicy:
    """Per-turn adaptive retry tracker (evidence-gated, failure-isolated)."""

    def __init__(
        self,
        *,
        max_strategies: int = 3,
        enabled: bool = True,
        max_directives_per_turn: int | None = None,
        capability_escalation_enabled: bool = False,
        max_capability_escalations_per_turn: int = 1,
    ) -> None:
        self._max_strategies = max(1, int(max_strategies or 3))
        self._enabled = bool(enabled)
        self._max_directives = max(
            1,
            int(
                max_directives_per_turn
                if max_directives_per_turn is not None
                else self._max_strategies
            ),
        )
        # Capability escalation is strictly bounded to one per turn (opt-in).
        self._capability_escalation_enabled = bool(capability_escalation_enabled)
        self._max_capability_escalations = max(
            1, min(1, int(max_capability_escalations_per_turn or 1))
        )
        self._capability_escalations_used = 0
        self._capability_escalation_history: list[dict[str, Any]] = []
        self._turn_id = ""
        self._edit_generation = 0
        self._edit_fingerprint = ""
        self._attempts: list[FailureAttempt] = []
        self._streak: list[FailureAttempt] = []
        self._directives_emitted = 0
        self._blocker: BlockerReport | None = None

    # ── properties ─────────────────────────────────────────────────────────

    @property
    def max_strategies(self) -> int:
        return self._max_strategies

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def attempts(self) -> list[FailureAttempt]:
        return list(self._attempts)

    @property
    def distinct_strategies(self) -> int:
        return len({attempt.strategy_fingerprint for attempt in self._streak})

    @property
    def blocker_report(self) -> BlockerReport | None:
        return self._blocker

    @property
    def capability_escalation_enabled(self) -> bool:
        return self._capability_escalation_enabled

    @property
    def capability_escalations_used(self) -> int:
        return self._capability_escalations_used

    @property
    def capability_escalation_history(self) -> list[dict[str, Any]]:
        return [dict(item) for item in self._capability_escalation_history]

    @property
    def failure_classes(self) -> list[str]:
        return [attempt.failure_class for attempt in self._attempts]

    def distinct_relevant_strategies(
        self,
        failure_classes: Sequence[str] | None = (
            "implementation_bug",
            "verification",
        ),
    ) -> int:
        """Distinct strategy fingerprints this turn for the given classes."""
        allowed = {str(c) for c in (failure_classes or ())}
        fingerprints = {
            attempt.strategy_fingerprint
            for attempt in self._attempts
            if not allowed or attempt.failure_class in allowed
        }
        return len(fingerprints)

    def note_capability_escalation(
        self,
        role: str = "",
        *,
        max_per_turn: int | None = None,
        enabled: bool | None = None,
    ) -> bool:
        """Consume the per-turn capability-escalation budget (strictly max 1)."""
        allowed = (
            self._capability_escalation_enabled if enabled is None else bool(enabled)
        )
        if not allowed:
            return False
        limit = max(
            1,
            min(
                1,
                int(
                    max_per_turn
                    if max_per_turn is not None
                    else self._max_capability_escalations
                ),
            ),
        )
        if self._capability_escalations_used >= limit:
            return False
        self._capability_escalations_used += 1
        self._capability_escalation_history.append(
            {"role": str(role or ""), "ts": time.time()}
        )
        return True

    def evaluate_capability_escalation(
        self,
        *,
        current_role: str = "primary",
        risk_level: str = "low",
        configured_roles: Sequence[str] | Mapping[str, Any] | None = None,
        preferred_models: Mapping[str, str] | None = None,
        escalate_role: str | None = None,
        role_models: Mapping[str, str] | None = None,
        working_state_store: Any | None = None,
        failure_analysis: Any | None = None,
        enabled: bool | None = None,
        record: bool = True,
        min_distinct_strategies: int = 2,
    ) -> Any:
        """Evaluate evidence-based capability escalation from recorded attempts.

        Separate from transport/availability failover.  Returns a
        :class:`~kimi_cli.soul.model_router.EscalationDecision`; when
        ``record=True`` a positive decision consumes the max-1-per-turn budget.
        """
        try:
            from kimi_cli.soul.model_router import (
                EscalationDecision,
                evaluate_capability_escalation as _evaluate,
            )

            relevant = ("implementation_bug", "verification")
            distinct = self.distinct_relevant_strategies(relevant)
            classes = [attempt.failure_class for attempt in self._attempts]
            enabled_flag = (
                self._capability_escalation_enabled if enabled is None else bool(enabled)
            )
            decision = _evaluate(
                current_role=current_role,
                risk_level=risk_level,
                distinct_strategies=distinct,
                failure_classes=classes,
                escalations_used=self._capability_escalations_used,
                max_escalations=self._max_capability_escalations,
                configured_roles=configured_roles,
                preferred_models=preferred_models,
                escalate_role=escalate_role,
                role_models=role_models,
                enabled=enabled_flag,
                min_distinct_strategies=min_distinct_strategies,
                allowed_failure_classes=relevant,
                working_state_store=working_state_store,
                failure_analysis=failure_analysis,
            )
            if decision.escalate and record:
                self.note_capability_escalation(decision.to_role, enabled=enabled_flag)
            return decision
        except Exception:  # noqa: BLE001 — policy must never break a turn
            try:
                from kimi_cli.soul.model_router import EscalationDecision

                return EscalationDecision(
                    escalate=False,
                    reason="capability escalation evaluation failed; staying on current role",
                )
            except Exception:
                return None

    # ── turn lifecycle ─────────────────────────────────────────────────────

    def begin_turn(
        self,
        turn_id: str = "",
        *,
        max_strategies: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        if max_strategies is not None:
            self._max_strategies = max(1, int(max_strategies or 1))
        if enabled is not None:
            self._enabled = bool(enabled)
        if turn_id != self._turn_id:
            self._turn_id = turn_id
            self.reset()

    def reset(self) -> None:
        self._edit_generation = 0
        self._edit_fingerprint = ""
        self._attempts = []
        self._streak = []
        self._directives_emitted = 0
        self._blocker = None
        self._capability_escalations_used = 0
        self._capability_escalation_history = []

    def note_edit(
        self,
        *,
        changed_files: Sequence[str] | None = None,
        edit_fingerprint: str | None = None,
    ) -> bool:
        """Record an intervening edit; resets the repeated-failure streak.

        Returns True when the edit advanced the generation (a new/different
        edit fingerprint was observed).
        """
        fingerprint = str(edit_fingerprint) if edit_fingerprint is not None else ""
        if changed_files:
            joined = "|".join(sorted(str(p) for p in changed_files if str(p).strip()))
            fingerprint = f"{fingerprint}|{joined}" if fingerprint else joined
        if fingerprint and fingerprint == self._edit_fingerprint:
            return False
        self._edit_generation += 1
        self._edit_fingerprint = fingerprint
        # An intervening edit is a new hypothesis: clear the stuck streak.
        self._streak = []
        self._directives_emitted = 0
        return True

    # ── failure ingestion ──────────────────────────────────────────────────

    def record_failure(
        self,
        analysis: FailureAnalysis | Any,
        *,
        command: str = "",
        repo_hash: str = "",
        step_no: int | None = None,
        edit_fingerprint: str | None = None,
        evidence_refs: Sequence[str] | None = None,
    ) -> RetryDecision:
        """Record one failing attempt and decide whether to nudge or escalate."""
        try:
            failure_class = str(getattr(analysis, "failure_class", "implementation_bug") or "implementation_bug")
            signature = str(getattr(analysis, "signature", "") or "")
            summary = str(getattr(analysis, "summary", "") or "")
            is_blocker = bool(getattr(analysis, "is_environment_blocker", False))

            if edit_fingerprint is not None:
                self.note_edit(edit_fingerprint=edit_fingerprint)
            elif repo_hash and repo_hash != self._edit_fingerprint:
                self.note_edit(edit_fingerprint=repo_hash)

            normalized_command = _normalize_command(command)
            if not signature:
                signature = xxhash.xxh64(
                    f"{failure_class}|{normalized_command}|{summary}".encode(
                        "utf-8", errors="replace"
                    )
                ).hexdigest()[:16]
            fingerprint_basis = (
                f"{failure_class}|{signature}|{normalized_command}|"
                f"gen{self._edit_generation}|{self._edit_fingerprint}"
            )
            strategy_fingerprint = xxhash.xxh64(
                fingerprint_basis.encode("utf-8", errors="replace")
            ).hexdigest()[:16]
            attempt = FailureAttempt(
                failure_class=failure_class,
                signature=signature,
                strategy_fingerprint=strategy_fingerprint,
                command=command,
                repo_hash=str(repo_hash or ""),
                edit_generation=self._edit_generation,
                step_no=step_no,
                summary=summary[:300],
            )
            repeated = any(
                prior.strategy_fingerprint == strategy_fingerprint
                for prior in self._streak
            )
            # Attempts are always recorded so capability escalation can use the
            # evidence even when adaptive retry directives are disabled.
            self._attempts.append(attempt)
            self._streak.append(attempt)
            distinct = self.distinct_strategies

            if not self._enabled:
                return RetryDecision(
                    action="none",
                    repeated=False,
                    failure_class=failure_class,
                    signature=signature,
                    distinct_strategies=distinct,
                )

            refs = list(evidence_refs) if evidence_refs else self._evidence_refs(analysis)

            # 1. Unresolvable environment / budget blockers escalate immediately.
            if failure_class in ("environment", "loop_or_budget") and is_blocker:
                report = self._build_blocker(
                    blocker_type=failure_class,
                    attempted=self._streak,
                    evidence_refs=refs,
                    recommended=self._recommendation_for(failure_class, analysis),
                    summary=summary
                    or f"{failure_class} failure cannot be resolved automatically",
                )
                self._blocker = report
                return RetryDecision(
                    action="escalate_blocker",
                    blocker_report=report,
                    repeated=repeated,
                    distinct_strategies=distinct,
                    failure_class=failure_class,
                    signature=signature,
                )

            # 2. Too many distinct failed strategies -> structured blocker.
            if distinct >= self._max_strategies:
                blocker_type = (
                    "stuck_failed_strategies"
                    if repeated
                    else "max_failed_strategies"
                )
                report = self._build_blocker(
                    blocker_type=blocker_type,
                    attempted=self._streak,
                    evidence_refs=refs,
                    recommended=self._recommendation_for("max_failed_strategies", analysis),
                    summary=(
                        f"{failure_class} failures persisted across {distinct} distinct "
                        f"strategy attempts"
                    ),
                )
                self._blocker = report
                return RetryDecision(
                    action="escalate_blocker",
                    blocker_report=report,
                    repeated=repeated,
                    distinct_strategies=distinct,
                    failure_class=failure_class,
                    signature=signature,
                )

            # 3. Repeated identical strategy without progress -> recovery directive.
            if repeated:
                if self._directives_emitted >= self._max_directives:
                    report = self._build_blocker(
                        blocker_type="stuck_repetition",
                        attempted=self._streak,
                        evidence_refs=refs,
                        recommended=self._recommendation_for("stuck_repetition", analysis),
                        summary=(
                            "the same failing command/diagnostic was repeated without "
                            "an intervening edit or a new hypothesis"
                        ),
                    )
                    self._blocker = report
                    return RetryDecision(
                        action="escalate_blocker",
                        blocker_report=report,
                        repeated=True,
                        distinct_strategies=distinct,
                        failure_class=failure_class,
                        signature=signature,
                    )
                self._directives_emitted += 1
                repeat_count = sum(
                    1
                    for prior in self._streak
                    if prior.strategy_fingerprint == strategy_fingerprint
                )
                directive = self._build_directive(
                    analysis,
                    command=command,
                    repeat_count=repeat_count,
                    directive_index=self._directives_emitted,
                )
                return RetryDecision(
                    action="recovery_directive",
                    directive=directive,
                    repeated=True,
                    distinct_strategies=distinct,
                    failure_class=failure_class,
                    signature=signature,
                )

            # 4. New distinct strategy below the escalation threshold: record only.
            return RetryDecision(
                action="none",
                repeated=False,
                distinct_strategies=distinct,
                failure_class=failure_class,
                signature=signature,
            )
        except Exception as exc:  # noqa: BLE001 — policy must never break a turn
            return RetryDecision(
                action="none",
                failure_class="implementation_bug",
                signature="",
                distinct_strategies=self.distinct_strategies,
            )

    # ── rendering helpers ──────────────────────────────────────────────────

    @staticmethod
    def _evidence_refs(analysis: FailureAnalysis | Any) -> list[str]:
        refs: list[str] = []
        culprit = getattr(analysis, "culprit", None)
        if isinstance(culprit, Mapping):
            path = str(culprit.get("path") or "")
            line = culprit.get("line")
            if path:
                refs.append(f"{path}:{line}" if line else path)
        for item in getattr(analysis, "diagnostics", None) or []:
            if not isinstance(item, Mapping):
                continue
            path = str(item.get("path") or "")
            if not path:
                continue
            line = item.get("line")
            col = item.get("col")
            loc = f"{path}:{line}" if line else path
            if col:
                loc += f":{col}"
            if loc not in refs:
                refs.append(loc)
        for name in getattr(analysis, "test_names", None) or []:
            if name and str(name) not in refs:
                refs.append(str(name))
        for signal in getattr(analysis, "environment_signals", None) or []:
            marker = f"env:{signal}"
            if marker not in refs:
                refs.append(marker)
        return refs[:10]

    def _recommendation_for(self, blocker_type: str, analysis: FailureAnalysis | Any) -> str:
        if blocker_type == "environment":
            signals = ", ".join(getattr(analysis, "environment_signals", None) or [])
            detail = f" ({signals})" if signals else ""
            return (
                "Fix the environment blocker before retrying"
                + detail
                + ": install/configure the missing tool, package or venv, grant file "
                "permissions, or resolve the network/port/timeout issue."
            )
        if blocker_type == "loop_or_budget":
            return (
                "Raise the task token/cost budget or step limit, or split the task into "
                "a smaller scope before retrying."
            )
        if blocker_type == "stuck_repetition":
            return (
                "Redirect the agent: it repeated the same failing strategy without an "
                "intervening edit or new hypothesis. Provide new information, narrow the "
                "scope, or take over the failing step."
            )
        return (
            "Review the attempted strategies and evidence, then provide additional "
            "context/constraints or approve a different approach; the agent made "
            f"{len(self._streak)} distinct unsuccessful attempts."
        )

    def _build_blocker(
        self,
        *,
        blocker_type: str,
        attempted: Sequence[FailureAttempt],
        evidence_refs: Sequence[str],
        recommended: str,
        summary: str,
    ) -> BlockerReport:
        return BlockerReport(
            blocker_type=blocker_type,
            attempted_strategies=[attempt.to_dict() for attempt in attempted[-10:]],
            evidence_refs=list(evidence_refs)[:10],
            recommended_user_action=recommended,
            summary=summary[:400],
        )

    def _build_directive(
        self,
        analysis: FailureAnalysis | Any,
        *,
        command: str,
        repeat_count: int,
        directive_index: int,
    ) -> str:
        failure_class = str(getattr(analysis, "failure_class", "implementation_bug"))
        signature = str(getattr(analysis, "signature", "") or "")
        lines = [
            "[retry-policy] Repeated failure without progress"
            f" (repeat #{repeat_count}, directive {directive_index}).",
            f"Failure class: {failure_class}; signature: {signature}.",
        ]
        if command:
            lines.append(
                f"The command `{command[:200]}` failed again with the same signature and "
                "no intervening edit — repeating it unchanged will not help."
            )
        culprit = getattr(analysis, "culprit", None)
        if isinstance(culprit, Mapping) and culprit.get("path"):
            role = getattr(analysis, "culprit_role", "culprit")
            lines.append(
                f"Localized {role}: {culprit.get('path')}:{culprit.get('line', 0)}"
            )
        lines.extend(
            [
                "Required next step — form a NEW hypothesis or narrow isolation before "
                "re-running:",
                "- Read the exact failing assertion/error and inspect the implicated code "
                "and its callers.",
                "- Narrow the isolation: run only the failing test/command with verbose "
                "output to see the exact failure.",
                "- Change the code or the diagnostic hypothesis instead of repeating the "
                "same command.",
            ]
        )
        return "\n".join(lines)
