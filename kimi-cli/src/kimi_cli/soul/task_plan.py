"""Structured task planning, acceptance criteria and completion reports.


* :func:`classify_task_profile` — deterministic, zero-LLM classifier scoring a
  prompt + workspace signals into a :class:`TaskProfile` (complexity, risk
  level, recommended planning mode, clarification budget and reasoning).
* :class:`AcceptanceCriteriaStore` — structured acceptance criteria with
  evidence records, explicit waive/block justifications and supersede audit
  history, persisted atomically at ``<session.dir>/acceptance_criteria.json``
  through :mod:`kimi_cli.utils.io` (orjson).
* :class:`CompletionReport` — structured completion summary (criteria →
  changed files & diff stats → verification commands & outcomes → unverified
  risks / pre-existing failures → total tokens), attached to the
  turn outcome and ``TaskTokenLedger.record_task_outcome(...)``.
* Plan-resume helpers — persist the planner session id + plan file path in the
  session state (:class:`kimi_cli.session_state.PlanResumeState`) so an
  interrupted ``/plan`` run can resume cleanly.

Every persistence helper is failure-isolated: a broken or read-only session
directory must never break planning, verification or a turn.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import orjson
import regex as re
import xxhash

from kimi_cli.session_state import (
    PlanResumeState,
    load_session_state,
    save_session_state,
)
from kimi_cli.utils.io import atomic_write_bytes

__all__ = [
    "AcceptanceCriteriaStore",
    "AcceptanceCriterion",
    "CRITERIA_FILENAME",
    "CheckEvidence",
    "CompletionReport",
    "CriterionSource",
    "CriterionStatus",
    "PlanningMode",
    "RiskLevel",
    "TaskComplexity",
    "TaskProfile",
    "build_completion_report",
    "classify_task_profile",
    "clear_plan_resume_state",
    "load_plan_resume_state",
    "save_plan_resume_state",
]

# ---------------------------------------------------------------------------
# Task complexity / risk classification
# ---------------------------------------------------------------------------

TaskComplexity = Literal["trivial", "standard", "complex"]
RiskLevel = Literal["low", "medium", "high"]
PlanningMode = Literal["direct", "light_todo", "structured_plan"]

_SIGNAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "security",
        re.compile(
            r"\b(?:auth(?:entication|orization)?|login|sign[- ]?in|password|passwd|"
            r"secret|credential|oauth|jwt|session cookie|rbac|permission|"
            r"encrypt(?:ion)?|decrypt|crypto|tls|ssl|certificate|csrf|xss|"
            r"sql injection|security|vulnerab\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "db_schema_migration",
        re.compile(
            r"\b(?:migration|migrate|schema|alembic|ddl|alter\s+table|"
            r"create\s+table|foreign\s+key|database|postgres(?:ql)?|mysql|"
            r"sqlite|sql|backfill)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "concurrency",
        re.compile(
            r"\b(?:concurren\w*|race\s+condition|deadlock|mutex|locking|"
            r"lock(?:s|ed)?|semaphore|thread(?:ing|s)?|asyncio\.lock|atomic\w*|"
            r"parallel\w*|worker\s+pool|synchroniz\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "build_native_cpp",
        re.compile(
            r"\b(?:cmake|xmake|makefile|native|c\+\+|cpp|pybind\w*|runtime_py|"
            r"linker|kernel|simd|llvm|clang|gcc|msvc|build\s+system)\b|"
            r"\.(?:cpp|cc|cxx|hpp|hxx|c)\b",
            re.IGNORECASE,
        ),
    ),
)

_PROTECTED_PATH_RE = re.compile(
    r"(?:^|[\s`'\"/\\])(?:\.github/|bin/|D:/KimiX-native|AGENTS\.md|"
    r"KIMIX_NATIVE_VERSION|pyproject\.toml|package\.json|Cargo\.toml|"
    r"\.kimix/config\.json)",
    re.IGNORECASE,
)

_COMPLEX_RE = re.compile(
    r"\b(?:refactor|architect\w*|redesign|cross[- ](?:cutting|subsystem|module)|"
    r"multi[- ]repo|end[- ]to[- ]end|migrat\w*|performance|optimi[sz]\w*|"
    r"rewrite|overhaul|multi[- ]file|distributed|across\s+the\s+codebase)\b",
    re.IGNORECASE,
)

_TRIVIAL_RE = re.compile(
    r"\b(?:typo|rename|explain|what\s+is|what's|how\s+do\s+i|how\s+does|"
    r"why\s+does|readme|docs?|documentation|markdown|comment|docstring|"
    r"format|indent|fix\s+the\s+spelling|quick\s+question)\b",
    re.IGNORECASE,
)

_AMBIGUITY_RE = re.compile(
    r"\b(?:somehow|maybe|not\s+sure|either|or\s+something|depends|should\s+we|"
    r"could\s+be|possibly|perhaps|prefer|which\s+approach|options?)\b|\?",
    re.IGNORECASE,
)

_FILE_MENTION_RE = re.compile(
    r"[\w./\\-]+\.(?:py|pyi|ts|tsx|js|jsx|go|rs|c|cpp|h|hpp|java|rb|sql|json|"
    r"yaml|yml|toml|md|xmake|lua)\b",
    re.IGNORECASE,
)

_PROTECTED_PREFIXES = (
    "bin/",
    ".github/",
    "d:/kimix-native",
    "kimix-native/",
)

_PROTECTED_BASENAMES = frozenset(
    {
        "agents.md",
        "kimix_native_version",
        "pyproject.toml",
        "package.json",
        "cargo.toml",
        ".kimix/config.json",
    }
)


def _norm_path(path: str) -> str:
    text = str(path or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    return text


def _is_protected_path(path: str) -> bool:
    norm = _norm_path(path).lower()
    if not norm:
        return False
    if norm in _PROTECTED_BASENAMES:
        return True
    if norm.endswith("/.kimix/config.json"):
        return True
    return any(norm.startswith(prefix) or f"/{prefix}" in norm for prefix in _PROTECTED_PREFIXES)


def _high_fan_in_modules(
    work_dir: str | Path | None,
    dep_graph: Any | None,
    *,
    threshold: int = 8,
) -> set[str]:
    """Best-effort set of high-fan-in module paths."""
    result: set[str] = set()
    if dep_graph is not None:
        raw: Any = None
        if isinstance(dep_graph, Mapping):
            raw = dep_graph.get("high_fan_in") or dep_graph.get("high_fan_in_modules")
        else:
            raw = getattr(dep_graph, "high_fan_in", None)
        if raw is None:
            raw = getattr(dep_graph, "high_fan_in_modules", None)
        if isinstance(raw, (list, tuple, set, frozenset)):
            result |= {_norm_path(str(item)) for item in raw if str(item).strip()}
        if result:
            return result
    if work_dir is None:
        return result
    raw_dir = str(work_dir)
    if not raw_dir or raw_dir.startswith("<"):
        return result
    try:
        root = Path(raw_dir)
        from kimi_cli.repo.repo_map import repo_map_db_path

        if not repo_map_db_path(root).exists():
            return result
        from kimi_cli.repo.dep_graph import _load_edges

        indegree: dict[str, int] = {}
        for _src, dst, kind, _weight in _load_edges(root):
            if kind in ("import", "call", "reference"):
                key = _norm_path(dst)
                indegree[key] = indegree.get(key, 0) + 1
        result |= {mod for mod, deg in indegree.items() if deg >= threshold}
    except Exception:
        pass
    return result


@dataclass(slots=True)
class TaskProfile:
    """Deterministic complexity/risk profile for one user request."""

    complexity: TaskComplexity = "standard"
    risk_level: RiskLevel = "low"
    recommended_planning_mode: PlanningMode = "light_todo"
    clarification_budget: int = 0
    signals: list[str] = field(default_factory=list)
    reasoning: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "complexity": self.complexity,
            "risk_level": self.risk_level,
            "recommended_planning_mode": self.recommended_planning_mode,
            "clarification_budget": self.clarification_budget,
            "signals": list(self.signals),
            "reasoning": list(self.reasoning),
        }

    @property
    def needs_planning(self) -> bool:
        return self.recommended_planning_mode != "direct"


def classify_task_profile(
    prompt: str,
    work_dir: str | Path | None = None,
    *,
    changed_files: Iterable[str] | None = None,
    dep_graph: Any | None = None,
) -> TaskProfile:
    """Classify a request deterministically (zero LLM) into a planning profile.

    Signals considered: security/auth, DB schema/migrations, concurrency/locks,
    build/native C++, protected paths, high-fan-in modules from the
    dependency graph, prompt complexity markers, mentioned files and ambiguity
    cues. Never raises.
    """
    try:
        text = str(prompt or "").strip()
        if not text:
            return TaskProfile(
                complexity="standard",
                risk_level="low",
                recommended_planning_mode="light_todo",
                clarification_budget=0,
                reasoning=["empty prompt: default standard/light plan"],
            )
        signals: list[str] = []
        reasoning: list[str] = []
        files = [
            _norm_path(str(item))
            for item in (changed_files or [])
            if str(item).strip()
        ]
        mentioned = {_norm_path(m) for m in _FILE_MENTION_RE.findall(text) if m}
        all_paths = set(files) | mentioned

        hit_categories: dict[str, bool] = {}
        for name, pattern in _SIGNAL_PATTERNS:
            hit = bool(pattern.search(text))
            if name == "build_native_cpp" and any(
                p.endswith((".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".hxx"))
                for p in all_paths
            ):
                hit = True
            hit_categories[name] = hit
            if hit:
                signals.append(name)
                reasoning.append(f"matched risk signal: {name}")

        protected = bool(_PROTECTED_PATH_RE.search(text)) or any(
            _is_protected_path(p) for p in all_paths
        )
        if protected:
            signals.append("protected_path")
            reasoning.append("prompt/files touch protected paths (bin/, AGENTS.md, manifests)")

        high_fan_in = _high_fan_in_modules(work_dir, dep_graph)
        fan_in_hit = bool({_norm_path(p) for p in all_paths} & high_fan_in)
        if fan_in_hit:
            signals.append("high_fan_in_module")
            reasoning.append(
                "touches a high-fan-in module from the dependency graph: "
                + ", ".join(sorted({_norm_path(p) for p in all_paths} & high_fan_in)[:5])
            )

        complex_hits = [m.lower() for m in _COMPLEX_RE.findall(text)]
        if complex_hits:
            signals.append("complex_prompt")
            reasoning.append("complex markers: " + ", ".join(complex_hits[:5]))

        trivial_hits = [m.lower() for m in _TRIVIAL_RE.findall(text)]
        if trivial_hits:
            signals.append("trivial_prompt")
            reasoning.append("trivial markers: " + ", ".join(trivial_hits[:5]))

        if len(all_paths) >= 2:
            signals.append("multi_file")
            reasoning.append(f"mentions/touches {len(all_paths)} files")
        if len(text) > 700:
            signals.append("long_prompt")

        ambiguous = bool(_AMBIGUITY_RE.search(text))
        if ambiguous:
            signals.append("ambiguous")
            reasoning.append("ambiguity cues detected")

        high_risk_flags = [
            name
            for name in (
                "security",
                "db_schema_migration",
                "concurrency",
                "build_native_cpp",
            )
            if hit_categories.get(name)
        ]
        if protected:
            high_risk_flags.append("protected_path")
        if fan_in_hit:
            high_risk_flags.append("high_fan_in_module")

        # ── risk level ─────────────────────────────────────────────────────
        if high_risk_flags:
            risk_level: RiskLevel = "high"
            reasoning.append("high risk: " + ", ".join(high_risk_flags))
        elif (
            complex_hits
            or len(all_paths) >= 2
            or len(text) > 700
            or re.search(r"\b(?:api|interface|dependency|dependencies|config|refactor)\b", text, re.IGNORECASE)
        ):
            risk_level = "medium"
        else:
            risk_level = "low"

        # ── complexity ─────────────────────────────────────────────────────
        if high_risk_flags or complex_hits or len(all_paths) >= 3:
            complexity: TaskComplexity = "complex"
        elif (
            trivial_hits
            and len(all_paths) <= 1
            and len(text) <= 240
            and not complex_hits
        ):
            complexity = "trivial"
        else:
            complexity = "standard"

        # ── planning mode ──────────────────────────────────────────────────
        if complexity == "trivial" and risk_level == "low":
            planning_mode: PlanningMode = "direct"
        elif complexity == "complex" or risk_level == "high":
            planning_mode = "structured_plan"
        else:
            planning_mode = "light_todo"

        # ── clarification budget ───────────────────────────────────────────
        budget = 0
        if complexity == "trivial":
            budget = 0
        elif risk_level == "high":
            # 1 for a clear high-risk task; ambiguous / multi-signal high-risk
            # tasks get up to 3 clarification slots.
            budget = 1 + (1 if ambiguous else 0) + (1 if len(high_risk_flags) >= 2 else 0)
            budget = min(3, budget)
        elif complexity == "complex":
            budget = 1 + (1 if ambiguous else 0)
        elif risk_level == "medium" and ambiguous:
            budget = 1
        if budget > 0 and re.search(
            r"\b(?:read the repo|see the code|inspect the code)\b", text, re.IGNORECASE
        ):
            budget = max(0, budget - 1)
            reasoning.append("ambiguity resolvable by reading the repo: clarification reduced")

        return TaskProfile(
            complexity=complexity,
            risk_level=risk_level,
            recommended_planning_mode=planning_mode,
            clarification_budget=budget,
            signals=signals,
            reasoning=reasoning,
        )
    except Exception:
        # Classification is advisory and must never break a run.
        return TaskProfile()


# ---------------------------------------------------------------------------
# Acceptance criteria
# ---------------------------------------------------------------------------

CriterionStatus = Literal[
    "pending",
    "in_progress",
    "verified",
    "failed",
    "waived",
    "blocked",
]
CriterionSource = Literal["user", "inferred", "plan"]

_VALID_STATUSES: frozenset[str] = frozenset(
    {"pending", "in_progress", "verified", "failed", "waived", "blocked"}
)
_VALID_SOURCES: frozenset[str] = frozenset({"user", "inferred", "plan"})

CRITERIA_FILENAME = "acceptance_criteria.json"
_MAX_EVIDENCE_PER_CRITERION = 50
_MAX_AUDIT_ENTRIES = 1000


def _normalize_status(value: Any) -> CriterionStatus:
    text = str(value or "").strip().lower().replace("-", "_")
    if text == "done" or text == "satisfied":
        text = "verified"
    if text not in _VALID_STATUSES:
        raise ValueError(
            f"invalid criterion status '{value}'; expected one of: "
            + ", ".join(sorted(_VALID_STATUSES))
        )
    return text  # type: ignore[return-value]


def _normalize_source(value: Any) -> CriterionSource:
    text = str(value or "").strip().lower()
    if text not in _VALID_SOURCES:
        return "user"
    return text  # type: ignore[return-value]


@dataclass(slots=True)
class CheckEvidence:
    """One recorded verification outcome attached to a criterion."""

    command: str = ""
    exit_code: int | None = None
    timestamp: float = field(default_factory=time.time)
    passed: bool = True
    path_refs: list[str] = field(default_factory=list)
    detail: str = ""
    tool: str = ""
    turn_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "exit_code": self.exit_code,
            "timestamp": self.timestamp,
            "passed": bool(self.passed),
            "path_refs": list(self.path_refs),
            "detail": self.detail,
            "tool": self.tool,
            "turn_id": self.turn_id,
        }

    @classmethod
    def from_dict(cls, data: Any) -> CheckEvidence:
        if isinstance(data, CheckEvidence):
            return data
        if not isinstance(data, Mapping):
            return cls()
        raw_code = data.get("exit_code")
        exit_code: int | None
        if isinstance(raw_code, bool) or not isinstance(raw_code, (int, float)):
            exit_code = None
        else:
            exit_code = int(raw_code)
        raw_ts = data.get("timestamp")
        timestamp = float(raw_ts) if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool) else time.time()
        refs_raw = data.get("path_refs") or data.get("files") or []
        refs = [str(item) for item in refs_raw if str(item).strip()] if isinstance(refs_raw, (list, tuple)) else []
        return cls(
            command=str(data.get("command") or ""),
            exit_code=exit_code,
            timestamp=timestamp,
            passed=bool(data.get("passed", exit_code == 0)),
            path_refs=refs,
            detail=str(data.get("detail") or ""),
            tool=str(data.get("tool") or ""),
            turn_id=str(data["turn_id"]) if data.get("turn_id") is not None else None,
        )

    @classmethod
    def from_check(cls, check: Any, *, turn_id: str | None = None) -> CheckEvidence:
        """Build evidence from a :class:`VerificationCheck` or evidence dict."""
        if isinstance(check, CheckEvidence):
            if turn_id is not None and check.turn_id is None:
                check.turn_id = turn_id
            return check
        if isinstance(check, Mapping):
            evidence = cls.from_dict(check)
            if turn_id is not None and evidence.turn_id is None:
                evidence.turn_id = turn_id
            return evidence
        getter = getattr(check, "evidence", None)
        if callable(getter):
            try:
                data = getter()
            except Exception:
                data = None
            if isinstance(data, Mapping):
                evidence = cls.from_dict(data)
                if turn_id is not None and evidence.turn_id is None:
                    evidence.turn_id = turn_id
                return evidence
        files = getattr(check, "files", ()) or ()
        return cls(
            command=str(getattr(check, "command", "") or ""),
            exit_code=(
                int(getattr(check, "exit_code"))
                if isinstance(getattr(check, "exit_code", None), (int, float))
                and not isinstance(getattr(check, "exit_code", None), bool)
                else None
            ),
            timestamp=float(getattr(check, "timestamp", time.time()) or time.time()),
            passed=bool(getattr(check, "passed", True)),
            path_refs=[str(f) for f in files if str(f).strip()],
            detail=str(getattr(check, "detail", "") or ""),
            tool=str(getattr(check, "tool", "") or ""),
            turn_id=turn_id,
        )


@dataclass(slots=True)
class AcceptanceCriterion:
    """One acceptance criterion with evidence and audit history."""

    id: str
    text: str
    status: CriterionStatus = "pending"
    source: CriterionSource = "user"
    linked_todo_ids: list[str] = field(default_factory=list)
    linked_files: list[str] = field(default_factory=list)
    evidence: list[CheckEvidence] = field(default_factory=list)
    justification: str = ""
    superseded_by: str | None = None
    supersedes: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def description(self) -> str:
        """Alias kept for the plan's ``description`` field name."""
        return self.text

    def latest_passing_evidence(self) -> CheckEvidence | None:
        for entry in reversed(self.evidence):
            if entry.passed:
                return entry
        return None

    def latest_evidence(self) -> CheckEvidence | None:
        return self.evidence[-1] if self.evidence else None

    def has_passing_evidence(self) -> bool:
        return self.latest_passing_evidence() is not None

    def is_satisfied(self) -> bool:
        """Verified with passing evidence, or waived/blocked with justification."""
        if self.status == "verified" and self.has_passing_evidence():
            return True
        if self.status in ("waived", "blocked") and self.justification.strip():
            return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "status": self.status,
            "source": self.source,
            "linked_todo_ids": list(self.linked_todo_ids),
            "linked_files": list(self.linked_files),
            "evidence": [item.to_dict() for item in self.evidence],
            "justification": self.justification,
            "superseded_by": self.superseded_by,
            "supersedes": list(self.supersedes),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AcceptanceCriterion:
        now = time.time()
        text = str(data.get("text") or data.get("description") or "").strip()
        raw_status = str(data.get("status") or "pending").strip().lower()
        status: CriterionStatus = (
            raw_status if raw_status in _VALID_STATUSES else "pending"  # type: ignore[assignment]
        )
        linked_todo = data.get("linked_todo_ids")
        linked_files = data.get("linked_files")
        evidence_raw = data.get("evidence") or data.get("verification_evidence") or []
        supersedes_raw = data.get("supersedes") or []
        history_raw = data.get("history") or []
        created = data.get("created_at")
        updated = data.get("updated_at")
        return cls(
            id=str(data.get("id") or ""),
            text=text,
            status=status,
            source=_normalize_source(data.get("source")),
            linked_todo_ids=(
                [str(x) for x in linked_todo if str(x).strip()]
                if isinstance(linked_todo, (list, tuple))
                else []
            ),
            linked_files=(
                [str(x) for x in linked_files if str(x).strip()]
                if isinstance(linked_files, (list, tuple))
                else []
            ),
            evidence=[
                CheckEvidence.from_dict(item)
                for item in evidence_raw
                if isinstance(item, (Mapping, CheckEvidence))
            ]
            if isinstance(evidence_raw, (list, tuple))
            else [],
            justification=str(data.get("justification") or ""),
            superseded_by=(
                str(data["superseded_by"])
                if data.get("superseded_by") is not None
                else None
            ),
            supersedes=(
                [str(x) for x in supersedes_raw if str(x).strip()]
                if isinstance(supersedes_raw, (list, tuple))
                else []
            ),
            created_at=(
                float(created)
                if isinstance(created, (int, float)) and not isinstance(created, bool)
                else now
            ),
            updated_at=(
                float(updated)
                if isinstance(updated, (int, float)) and not isinstance(updated, bool)
                else now
            ),
            history=[dict(item) for item in history_raw if isinstance(item, Mapping)]
            if isinstance(history_raw, (list, tuple))
            else [],
        )


class AcceptanceCriteriaStore:
    """Structured acceptance criteria persisted in the session directory.

    File layout::

        {
          "version": 1,
          "updated_at": 1730000000.0,
          "next_id": 2,
          "criteria": [ {...AcceptanceCriterion...} ],
          "audit": [ {"ts": ..., "action": "created", "criterion_id": "AC-1"} ]
        }

    Persistence is failure-isolated and atomic (temp file + replace via
    :func:`kimi_cli.utils.io.atomic_write_bytes`, serialized with orjson).
    """

    FILENAME = CRITERIA_FILENAME

    def __init__(
        self,
        session_dir: str | Path | None = None,
        *,
        path: str | Path | None = None,
        session: Any | None = None,
    ) -> None:
        resolved: Path | None = None
        try:
            if path is not None:
                resolved = Path(path)
            elif session is not None:
                raw = _session_dir_of(session)
                if raw is not None:
                    resolved = raw / self.FILENAME
            elif session_dir is not None:
                raw_path = Path(str(session_dir))
                if raw_path.suffix.lower() == ".json":
                    resolved = raw_path
                else:
                    resolved = raw_path / self.FILENAME
        except Exception:
            resolved = None
        self._path: Path | None = resolved
        self.criteria: list[AcceptanceCriterion] = []
        self.audit: list[dict[str, Any]] = []
        self._next_index: int = 1
        self.last_save_error: str | None = None
        self.reload()

    # ── persistence ────────────────────────────────────────────────────────

    @property
    def path(self) -> Path | None:
        return self._path

    def reload(self) -> None:
        """Load criteria from disk (missing/corrupt file -> empty store)."""
        self.criteria = []
        self.audit = []
        self._next_index = 1
        path = self._path
        if path is None:
            return
        try:
            if not path.is_file():
                return
            data = orjson.loads(path.read_bytes())
            if not isinstance(data, dict):
                return
            loaded: list[AcceptanceCriterion] = []
            for item in data.get("criteria") or []:
                if not isinstance(item, Mapping):
                    continue
                criterion = AcceptanceCriterion.from_dict(item)
                if criterion.id:
                    loaded.append(criterion)
            self.criteria = loaded
            self.audit = [
                dict(item) for item in (data.get("audit") or []) if isinstance(item, Mapping)
            ]
            next_id = data.get("next_id")
            if isinstance(next_id, (int, float)) and not isinstance(next_id, bool) and next_id >= 1:
                self._next_index = int(next_id)
            else:
                self._next_index = self._compute_next_index()
        except Exception as exc:  # noqa: BLE001 — failure-isolated persistence
            self.last_save_error = f"load failed: {exc}"
            self.criteria = []
            self.audit = []
            self._next_index = 1

    load = reload

    def _compute_next_index(self) -> int:
        highest = 0
        for criterion in self.criteria:
            match = re.match(r"AC-(\d+)$", criterion.id)
            if match:
                highest = max(highest, int(match.group(1)))
        return highest + 1

    def save(self) -> bool:
        """Atomically persist the store; returns False on any I/O error."""
        path = self._path
        if path is None:
            return True
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "version": 1,
                "updated_at": time.time(),
                "next_id": self._next_index,
                "criteria": [criterion.to_dict() for criterion in self.criteria],
                "audit": list(self.audit),
            }
            atomic_write_bytes(
                path,
                orjson.dumps(payload, option=orjson.OPT_INDENT_2),
            )
            self.last_save_error = None
            return True
        except Exception as exc:  # noqa: BLE001 — never break the turn on disk errors
            self.last_save_error = str(exc)
            return False

    # ── lookups ────────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.criteria)

    def __iter__(self):
        return iter(self.criteria)

    def get(self, criterion_id: str) -> AcceptanceCriterion | None:
        for criterion in self.criteria:
            if criterion.id == criterion_id:
                return criterion
        return None

    find = get

    def active_criteria(self) -> list[AcceptanceCriterion]:
        """Criteria that are part of the current plan (not superseded)."""
        return [c for c in self.criteria if not c.superseded_by]

    def unmet_criteria(self) -> list[AcceptanceCriterion]:
        """Active criteria not satisfied (no passing evidence, no justification)."""
        return [c for c in self.active_criteria() if not c.is_satisfied()]

    def criteria_for_todo(self, todo_id: str) -> list[AcceptanceCriterion]:
        key = str(todo_id or "").strip()
        if not key:
            return []
        return [
            c
            for c in self.active_criteria()
            if key in c.linked_todo_ids or key == c.id
        ]

    # ── audit ──────────────────────────────────────────────────────────────

    def _record_audit(
        self, action: str, criterion_id: str | None = None, **details: Any
    ) -> None:
        entry: dict[str, Any] = {
            "ts": time.time(),
            "action": action,
            "criterion_id": criterion_id,
        }
        entry.update(details)
        self.audit.append(entry)
        if len(self.audit) > _MAX_AUDIT_ENTRIES:
            del self.audit[: len(self.audit) - _MAX_AUDIT_ENTRIES]

    # ── mutations ──────────────────────────────────────────────────────────

    def add_criterion(
        self,
        text: str,
        *,
        criterion_id: str | None = None,
        source: str = "user",
        linked_todo_ids: Iterable[str] | None = None,
        linked_files: Iterable[str] | None = None,
        supersedes: Iterable[str] | None = None,
        status: str = "pending",
    ) -> AcceptanceCriterion:
        """Add a criterion; ``supersedes`` links old ids into the audit trail."""
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("criterion text must be non-empty")
        now = time.time()
        if criterion_id is not None:
            cid = str(criterion_id).strip()
            if not cid:
                raise ValueError("criterion_id must be non-empty")
            if self.get(cid) is not None:
                raise ValueError(f"criterion id already exists: {cid}")
            match = re.match(r"AC-(\d+)$", cid)
            if match:
                self._next_index = max(self._next_index, int(match.group(1)) + 1)
        else:
            cid = f"AC-{self._next_index}"
            while self.get(cid) is not None:
                self._next_index += 1
                cid = f"AC-{self._next_index}"
            self._next_index += 1
        normalized_status = _normalize_status(status)
        superseded_ids = [str(item).strip() for item in (supersedes or []) if str(item).strip()]
        criterion = AcceptanceCriterion(
            id=cid,
            text=clean_text,
            status=normalized_status,
            source=_normalize_source(source),
            linked_todo_ids=[str(t).strip() for t in (linked_todo_ids or []) if str(t).strip()],
            linked_files=[str(f).strip() for f in (linked_files or []) if str(f).strip()],
            supersedes=superseded_ids,
            created_at=now,
            updated_at=now,
        )
        criterion.history.append(
            {"ts": now, "action": "created", "to_status": normalized_status}
        )
        for old_id in superseded_ids:
            old = self.get(old_id)
            if old is None or old.superseded_by is not None:
                continue
            old.superseded_by = cid
            old.updated_at = now
            old.history.append(
                {
                    "ts": now,
                    "action": "superseded",
                    "superseded_by": cid,
                    "note": clean_text[:200],
                }
            )
            self._record_audit(
                "superseded", old.id, superseded_by=cid, reason=clean_text[:300]
            )
        self.criteria.append(criterion)
        self._record_audit(
            "created",
            cid,
            text=clean_text[:300],
            source=criterion.source,
            supersedes=superseded_ids,
        )
        self.save()
        return criterion

    def add_criteria(
        self,
        items: str | Iterable[Any],
        *,
        source: str = "user",
        linked_todo_ids: Iterable[str] | None = None,
        linked_files: Iterable[str] | None = None,
        supersedes: Iterable[str] | None = None,
    ) -> list[AcceptanceCriterion]:
        """Batch-add criteria (strings, dicts or ``(text, ...)`` items)."""
        if isinstance(items, str):
            entries: list[Any] = [items]
            shared_todo = list(linked_todo_ids or [])
            shared_files = list(linked_files or [])
        elif isinstance(items, Mapping):
            entries = [items]
            shared_todo = list(linked_todo_ids or [])
            shared_files = list(linked_files or [])
        else:
            entries = list(items)
            shared_todo = list(linked_todo_ids or [])
            shared_files = list(linked_files or [])
        added: list[AcceptanceCriterion] = []
        for entry in entries:
            if isinstance(entry, Mapping):
                item_todos = list(entry.get("linked_todo_ids") or shared_todo)
                item_files = list(entry.get("linked_files") or shared_files)
                item_supersedes = list(entry.get("supersedes") or supersedes or [])
                added.append(
                    self.add_criterion(
                        str(entry.get("text") or entry.get("description") or ""),
                        criterion_id=entry.get("id") or entry.get("criterion_id"),
                        source=str(entry.get("source") or source),
                        linked_todo_ids=item_todos,
                        linked_files=item_files,
                        supersedes=item_supersedes,
                        status=str(entry.get("status") or "pending"),
                    )
                )
            else:
                added.append(
                    self.add_criterion(
                        str(entry),
                        source=source,
                        linked_todo_ids=shared_todo,
                        linked_files=shared_files,
                        supersedes=supersedes,
                    )
                )
        return added

    def update_status(
        self,
        criterion_id: str,
        status: str,
        *,
        justification: str | None = None,
        note: str | None = None,
    ) -> AcceptanceCriterion | None:
        criterion = self.get(criterion_id)
        if criterion is None:
            return None
        new_status = _normalize_status(status)
        if new_status in ("waived", "blocked"):
            justification_text = (
                justification if justification is not None else criterion.justification
            ).strip()
            if not justification_text:
                raise ValueError(
                    f"status '{new_status}' requires a non-empty justification"
                )
            criterion.justification = justification_text
        elif justification is not None:
            criterion.justification = justification.strip()
        old_status = criterion.status
        now = time.time()
        criterion.status = new_status
        criterion.updated_at = now
        criterion.history.append(
            {
                "ts": now,
                "action": "status_changed",
                "from_status": old_status,
                "to_status": new_status,
                "note": (note or "")[:300],
            }
        )
        self._record_audit(
            "status_changed",
            criterion.id,
            from_status=old_status,
            to_status=new_status,
            note=(note or "")[:300],
        )
        self.save()
        return criterion

    def record_evidence(
        self,
        criterion_id: str,
        evidence: CheckEvidence | Mapping[str, Any] | Any | None = None,
        *,
        command: str = "",
        exit_code: int | None = None,
        passed: bool = True,
        path_refs: Iterable[str] = (),
        timestamp: float | None = None,
        tool: str = "",
        turn_id: str | None = None,
        detail: str = "",
        mark_verified: bool | None = None,
    ) -> AcceptanceCriterion | None:
        """Attach a verification evidence record and update criterion status."""
        criterion = self.get(criterion_id)
        if criterion is None:
            return None
        if evidence is not None:
            entry = CheckEvidence.from_check(evidence, turn_id=turn_id)
            if command and not entry.command:
                entry.command = command
            if exit_code is not None and entry.exit_code is None:
                entry.exit_code = exit_code
            if detail and not entry.detail:
                entry.detail = detail
            if timestamp is not None:
                entry.timestamp = timestamp
        else:
            entry = CheckEvidence(
                command=command,
                exit_code=exit_code,
                timestamp=timestamp if timestamp is not None else time.time(),
                passed=bool(passed),
                path_refs=[str(p) for p in path_refs if str(p).strip()],
                detail=detail,
                tool=tool,
                turn_id=turn_id,
            )
        criterion.evidence.append(entry)
        if len(criterion.evidence) > _MAX_EVIDENCE_PER_CRITERION:
            del criterion.evidence[: len(criterion.evidence) - _MAX_EVIDENCE_PER_CRITERION]
        now = time.time()
        criterion.updated_at = now
        old_status = criterion.status
        should_mark = mark_verified if mark_verified is not None else True
        if should_mark:
            new_status: CriterionStatus = "verified" if entry.passed else "failed"
            if old_status != new_status:
                criterion.status = new_status
                criterion.history.append(
                    {
                        "ts": now,
                        "action": "status_changed",
                        "from_status": old_status,
                        "to_status": new_status,
                        "note": f"evidence: {entry.command[:160]}".strip(),
                    }
                )
        criterion.history.append(
            {
                "ts": now,
                "action": "evidence",
                "passed": bool(entry.passed),
                "command": entry.command[:200],
                "exit_code": entry.exit_code,
            }
        )
        self._record_audit(
            "evidence",
            criterion.id,
            passed=bool(entry.passed),
            command=entry.command[:300],
            exit_code=entry.exit_code,
        )
        self.save()
        return criterion

    def waive(self, criterion_id: str, justification: str) -> AcceptanceCriterion | None:
        """Explicitly waive a criterion (non-empty justification required)."""
        return self.update_status(criterion_id, "waived", justification=justification)

    def block(self, criterion_id: str, justification: str) -> AcceptanceCriterion | None:
        """Explicitly block a criterion (non-empty justification required)."""
        return self.update_status(criterion_id, "blocked", justification=justification)

    def supersede(
        self, old_id: str, text: str, **kwargs: Any
    ) -> AcceptanceCriterion | None:
        """Add a criterion replacing *old_id*, preserving audit history."""
        if self.get(old_id) is None:
            return None
        supersedes = list(kwargs.pop("supersedes", []) or [])
        if old_id not in supersedes:
            supersedes.insert(0, old_id)
        return self.add_criterion(text, supersedes=supersedes, **kwargs)

    def link_todo(self, criterion_id: str, todo_id: str) -> AcceptanceCriterion | None:
        criterion = self.get(criterion_id)
        key = str(todo_id or "").strip()
        if criterion is None or not key:
            return None
        if key not in criterion.linked_todo_ids:
            criterion.linked_todo_ids.append(key)
            criterion.updated_at = time.time()
            criterion.history.append(
                {"ts": criterion.updated_at, "action": "linked_todo", "todo_id": key}
            )
            self._record_audit("linked_todo", criterion.id, todo_id=key)
            self.save()
        return criterion

    # ── automatic evidence helpers ─────────────────────────────────────────

    def _apply_evidence(
        self,
        checks: Sequence[Any],
        *,
        target_status: str,
        eligible_ids: Iterable[str] | None,
        turn_id: str | None,
    ) -> list[AcceptanceCriterion]:
        passed = target_status == "verified"
        evidence_entries = [
            CheckEvidence.from_check(check, turn_id=turn_id)
            for check in checks
        ]
        matching = [entry for entry in evidence_entries if entry.passed is passed]
        if not matching:
            return []
        chosen = matching[-1]
        eligible = set(eligible_ids) if eligible_ids is not None else None
        changed: list[AcceptanceCriterion] = []
        now = time.time()
        for criterion in self.active_criteria():
            if eligible is not None and criterion.id not in eligible:
                continue
            if criterion.status in ("waived", "blocked"):
                continue
            latest = (
                criterion.latest_passing_evidence()
                if passed
                else criterion.latest_evidence()
            )
            if (
                criterion.status == target_status
                and latest is not None
                and latest.passed is passed
                and latest.command == chosen.command
                and latest.exit_code == chosen.exit_code
            ):
                continue
            criterion.evidence.append(
                CheckEvidence(
                    command=chosen.command,
                    exit_code=chosen.exit_code,
                    timestamp=chosen.timestamp or now,
                    passed=passed,
                    path_refs=list(chosen.path_refs),
                    detail=chosen.detail,
                    tool=chosen.tool,
                    turn_id=turn_id or chosen.turn_id,
                )
            )
            if len(criterion.evidence) > _MAX_EVIDENCE_PER_CRITERION:
                del criterion.evidence[: len(criterion.evidence) - _MAX_EVIDENCE_PER_CRITERION]
            old_status = criterion.status
            criterion.status = target_status
            criterion.updated_at = now
            criterion.history.append(
                {
                    "ts": now,
                    "action": "status_changed",
                    "from_status": old_status,
                    "to_status": target_status,
                    "note": f"{'passing' if passed else 'failing'} check: {chosen.command[:160]}".strip(),
                }
            )
            self._record_audit(
                target_status, criterion.id, command=chosen.command[:300], exit_code=chosen.exit_code
            )
            changed.append(criterion)
        if changed:
            self.save()
        return changed

    def apply_passing_evidence(
        self,
        checks: Sequence[Any],
        *,
        eligible_ids: Iterable[str] | None = None,
        turn_id: str | None = None,
    ) -> list[AcceptanceCriterion]:
        """Verify eligible open criteria with the latest passing check."""
        return self._apply_evidence(
            checks,
            target_status="verified",
            eligible_ids=eligible_ids,
            turn_id=turn_id,
        )

    def apply_failing_evidence(
        self,
        checks: Sequence[Any],
        *,
        eligible_ids: Iterable[str] | None = None,
        turn_id: str | None = None,
    ) -> list[AcceptanceCriterion]:
        """Mark eligible open criteria failed using the latest failing check."""
        return self._apply_evidence(
            checks,
            target_status="failed",
            eligible_ids=eligible_ids,
            turn_id=turn_id,
        )

    def clear(self) -> None:
        self.criteria = []
        self.audit = []
        self._next_index = 1
        self.save()

    # ── summary ────────────────────────────────────────────────────────────

    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {status: 0 for status in sorted(_VALID_STATUSES)}
        for criterion in self.active_criteria():
            counts[criterion.status] = counts.get(criterion.status, 0) + 1
        return counts

    def render_summary(
        self, *, max_items: int = 10, include_satisfied: bool = True
    ) -> str:
        """Compact prompt-friendly summary of the active criteria."""
        active = self.active_criteria()
        if not active:
            return ""
        lines = ["Acceptance criteria:"]
        shown = 0
        for criterion in active:
            if not include_satisfied and criterion.is_satisfied():
                continue
            if shown >= max_items:
                remaining = len(active) - shown
                lines.append(f"- … and {remaining} more")
                break
            line = f"- [{criterion.status}] {criterion.id}: {criterion.text}"
            if criterion.status in ("waived", "blocked") and criterion.justification:
                line += f" (justification: {criterion.justification})"
            elif criterion.status == "failed":
                latest = criterion.latest_evidence()
                if latest is not None and latest.command:
                    line += f" (failing check: {latest.command[:120]})"
            lines.append(line)
            shown += 1
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Completion report
# ---------------------------------------------------------------------------


def _diff_stats(diff_text: str) -> tuple[int, int]:
    additions = 0
    deletions = 0
    for line in str(diff_text or "").splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+"):
            additions += 1
        elif line.startswith("-"):
            deletions += 1
    return additions, deletions


@dataclass(slots=True)
class CompletionReport:
    """Structured end-of-turn completion summary."""

    turn_id: str = ""
    generated_at: float = field(default_factory=time.time)
    criteria: list[dict[str, Any]] = field(default_factory=list)
    criteria_summary: dict[str, Any] = field(default_factory=dict)
    changed_files: list[dict[str, Any]] = field(default_factory=list)
    verification_commands: list[dict[str, Any]] = field(default_factory=list)
    unverified_risks: list[str] = field(default_factory=list)
    pre_existing_failures: list[str] = field(default_factory=list)
    token_totals: dict[str, Any] | None = None
    total_tokens: int = 0
    blocker_report: dict[str, Any] | None = None
    # Three-state result honesty: explicit override ("" = compute) or
    # "VERIFIED" / "UNVERIFIED" / "FAILED".
    status: str = ""
    goal_mode: str = ""
    gate_exhausted: bool = False
    unfinished_todos: list[str] = field(default_factory=list)
    guard_findings: list[dict[str, Any]] = field(default_factory=list)
    verifier_result: dict[str, Any] | None = None
    recommended_mode: str = ""

    @property
    def resolved_status(self) -> str:
        """Three-state completion status: VERIFIED / UNVERIFIED / FAILED.

        An explicit ``status`` override wins. Otherwise:
        * FAILED — blocker reported, a failed criterion, an active failing
          verification risk, or only-failing verification checks;
        * VERIFIED — no unverified risks, gate not exhausted, no unfinished
          todos, no high-severity guard finding, verifier absent or PASS, and
          objective passing evidence (a passing check or verifier PASS);
        * UNVERIFIED — everything else.
        """
        if self.status in ("VERIFIED", "UNVERIFIED", "FAILED"):
            return self.status
        criteria_failed = any(
            isinstance(criterion, Mapping)
            and str(criterion.get("status") or "").lower() == "failed"
            for criterion in self.criteria
        )
        risk_failed = any(
            str(risk).startswith(("verification failed:", "turn failed"))
            for risk in self.unverified_risks
        )
        checks = [
            check for check in self.verification_commands if isinstance(check, Mapping)
        ]
        any_passed = any(bool(check.get("passed")) for check in checks)
        only_failing = bool(checks) and not any_passed and any(
            not check.get("passed") for check in checks
        )
        if self.blocker_report or criteria_failed or risk_failed or only_failing:
            return "FAILED"
        has_high_guard = any(
            str(finding.get("severity", "")).lower() == "high"
            for finding in self.guard_findings
            if isinstance(finding, Mapping)
        )
        verifier = self.verifier_result if isinstance(self.verifier_result, Mapping) else {}
        verifier_verdict = str(verifier.get("verdict") or "").upper()
        if (
            not self.unverified_risks
            and not self.gate_exhausted
            and not self.unfinished_todos
            and not has_high_guard
            and (not verifier_verdict or verifier_verdict == "PASS")
            and (any_passed or verifier_verdict == "PASS")
        ):
            return "VERIFIED"
        return "UNVERIFIED"

    @property
    def verified_success(self) -> bool:
        return self.resolved_status == "VERIFIED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "generated_at": self.generated_at,
            "verified_success": self.verified_success,
            "status": self.resolved_status,
            "goal_mode": self.goal_mode,
            "gate_exhausted": self.gate_exhausted,
            "unfinished_todos": list(self.unfinished_todos),
            "guard_findings": list(self.guard_findings),
            "verifier_result": dict(self.verifier_result) if self.verifier_result else None,
            "recommended_mode": self.recommended_mode,
            "criteria": list(self.criteria),
            "criteria_summary": dict(self.criteria_summary),
            "changed_files": list(self.changed_files),
            "verification_commands": list(self.verification_commands),
            "unverified_risks": list(self.unverified_risks),
            "pre_existing_failures": list(self.pre_existing_failures),
            "token_totals": dict(self.token_totals) if self.token_totals else None,
            "total_tokens": self.total_tokens,
            "blocker_report": dict(self.blocker_report) if self.blocker_report else None,
        }

    def render(self) -> str:
        """Human-readable compact rendering (for summaries / handoffs)."""
        header = (
            f"Completion report [{self.resolved_status}]"
            + (f" (goal:{self.goal_mode})" if self.goal_mode else "")
            + ":"
        )
        lines = [header]
        if self.gate_exhausted:
            lines.append(
                "WARNING: Verification gate budget exhausted with unresolved gaps."
            )
        if self.unfinished_todos:
            lines.append("Unfinished todos:")
            lines.extend(f"- {item}" for item in self.unfinished_todos[:8])
            if len(self.unfinished_todos) > 8:
                lines.append(f"- … and {len(self.unfinished_todos) - 8} more")
        if self.criteria:
            counts = self.criteria_summary or {}
            parts = [f"[{c.get('status', 'pending')}] {c.get('id', '?')}: {c.get('text', '')}" for c in self.criteria[:8]]
            lines.append(
                f"Criteria ({len(self.criteria)}; "
                f"verified={counts.get('verified', 0)}, pending={counts.get('pending', 0)}, "
                f"failed={counts.get('failed', 0)}, waived={counts.get('waived', 0)}, "
                f"blocked={counts.get('blocked', 0)}): " + "; ".join(parts)
            )
        if self.changed_files:
            shown = ", ".join(
                f"{item.get('path')} (+{item.get('additions', 0)}/-{item.get('deletions', 0)})"
                for item in self.changed_files[:10]
            )
            lines.append(f"Changed files ({len(self.changed_files)}): {shown}")
        if self.verification_commands:
            checks = []
            for item in self.verification_commands[-6:]:
                verdict = "PASS" if item.get("passed") else "FAIL"
                cmd = str(item.get("command") or item.get("tool") or "?")[:120]
                checks.append(f"`{cmd}` {verdict} (exit {item.get('exit_code')})")
            lines.append("Verification: " + "; ".join(checks))
        if self.unverified_risks:
            lines.append("Unverified risks:")
            lines.extend(f"- {risk}" for risk in self.unverified_risks[:10])
        if self.pre_existing_failures:
            lines.append(
                "Pre-existing failures: " + ", ".join(self.pre_existing_failures[:8])
            )
        lines.append(f"Tokens: {self.total_tokens}")
        if self.blocker_report:
            lines.append(
                f"Blocker: {self.blocker_report.get('blocker_type', 'unknown')} — "
                f"{self.blocker_report.get('recommended_user_action', '')}"
            )
        if self.guard_findings:
            lines.append("Guard findings:")
            for finding in self.guard_findings[:6]:
                if not isinstance(finding, Mapping):
                    continue
                severity = str(finding.get("severity") or "info")
                kind = str(
                    finding.get("kind") or finding.get("guard") or "guard"
                )
                message = str(
                    finding.get("message") or finding.get("detail") or ""
                ).strip()
                lines.append(f"- [{severity}] {kind}: {message}")
            if len(self.guard_findings) > 6:
                lines.append(f"- … and {len(self.guard_findings) - 6} more")
        if isinstance(self.verifier_result, Mapping) and self.verifier_result:
            verdict = str(self.verifier_result.get("verdict") or "UNKNOWN")
            summary = str(self.verifier_result.get("summary") or "").strip()
            line = f"Verifier: {verdict}"
            if summary:
                line += f" — {summary}"
            lines.append(line)
            raw_gaps = self.verifier_result.get("gaps") or []
            if isinstance(raw_gaps, (list, tuple)):
                for gap in list(raw_gaps)[:5]:
                    if isinstance(gap, Mapping):
                        issue = str(
                            gap.get("issue") or gap.get("message") or ""
                        ).strip()
                        path = str(gap.get("path") or "").strip()
                        line = gap.get("line")
                        location = ""
                        if path:
                            location = (
                                f"{path}:{line}" if line is not None else path
                            )
                        text = issue or location or str(gap)
                        if location and issue:
                            text += f" ({location})"
                        lines.append(f"- gap: {text}")
                    else:
                        lines.append(f"- gap: {gap}")
        if self.recommended_mode:
            lines.append(
                f"Recommendation: consider /{self.recommended_mode} for durable execution."
            )
        return "\n".join(lines)


def build_completion_report(
    *,
    turn_id: str = "",
    analysis: Any | None = None,
    criteria_store: AcceptanceCriteriaStore | None = None,
    changed_files: Iterable[str] | None = None,
    edit_artifacts: Iterable[Mapping[str, Any]] | None = None,
    verification_checks: Sequence[Any] | None = None,
    token_totals: Mapping[str, Any] | None = None,
    pre_existing_failures: Iterable[str] | None = None,
    unverified_risks: Iterable[str] | None = None,
    blocker_report: Mapping[str, Any] | None = None,
    status: str = "",
    goal_mode: str = "",
    gate_exhausted: bool = False,
    unfinished_todos: Iterable[str] | None = None,
    guard_findings: Iterable[Mapping[str, Any]] | None = None,
    verifier_result: Mapping[str, Any] | None = None,
    recommended_mode: str = "",
) -> CompletionReport:
    """Assemble a :class:`CompletionReport` from turn signals."""
    report = CompletionReport(turn_id=turn_id)
    report.goal_mode = str(goal_mode or "")
    report.gate_exhausted = bool(gate_exhausted)
    report.recommended_mode = str(recommended_mode or "")

    # ── unfinished todos / guard findings / verifier result ────────────────
    todos_list: list[str] = []
    for item in unfinished_todos or []:
        text = str(item).strip()
        if text and text not in todos_list:
            todos_list.append(text)
    report.unfinished_todos = todos_list

    findings_list: list[dict[str, Any]] = []
    for item in guard_findings or []:
        if isinstance(item, Mapping):
            findings_list.append(dict(item))
            continue
        to_dict = getattr(item, "to_dict", None)
        if callable(to_dict):
            try:
                data = to_dict()
            except Exception:
                data = None
            if isinstance(data, Mapping):
                findings_list.append(dict(data))
    report.guard_findings = findings_list
    report.verifier_result = (
        dict(verifier_result) if isinstance(verifier_result, Mapping) else None
    )

    # ── criteria ───────────────────────────────────────────────────────────
    if criteria_store is not None:
        active = criteria_store.active_criteria()
        report.criteria = [criterion.to_dict() for criterion in active]
        counts = criteria_store.status_counts()
        counts["total"] = len(active)
        counts["superseded"] = len(criteria_store.criteria) - len(active)
        report.criteria_summary = counts
    else:
        report.criteria_summary = {"total": 0}

    # ── changed files & diff stats ─────────────────────────────────────────
    raw_paths: list[str] = []
    if analysis is not None:
        for path in list(getattr(analysis, "code_edited_paths", ()) or ()) + list(
            getattr(analysis, "edited_paths", ()) or ()
        ):
            if str(path).strip():
                raw_paths.append(str(path))
    for path in changed_files or []:
        if str(path).strip():
            raw_paths.append(str(path))
    changed_norm = {_norm_path(path) for path in raw_paths}
    stats: dict[str, dict[str, Any]] = {}
    for item in edit_artifacts or []:
        if not isinstance(item, Mapping):
            continue
        path = _norm_path(str(item.get("path") or ""))
        if not path:
            continue
        if changed_norm and path not in changed_norm:
            # Keep a suffix match for absolute-vs-relative artifact paths.
            if not any(
                path.endswith("/" + c) or c.endswith("/" + path) for c in changed_norm
            ):
                continue
        additions, deletions = _diff_stats(str(item.get("unified_diff") or ""))
        entry = stats.setdefault(
            path, {"path": path, "additions": 0, "deletions": 0, "patches": 0}
        )
        entry["additions"] += additions
        entry["deletions"] += deletions
        entry["patches"] += 1
    for path in sorted(changed_norm):
        stats.setdefault(path, {"path": path, "additions": 0, "deletions": 0, "patches": 0})
    report.changed_files = list(stats.values())

    # ── verification commands & outcomes ───────────────────────────────────
    checks: list[dict[str, Any]] = []
    seen_checks: set[tuple[str, str, int | None, bool]] = set()

    def _add_check(evidence: Mapping[str, Any]) -> None:
        key = (
            str(evidence.get("command") or ""),
            str(evidence.get("tool") or ""),
            evidence.get("exit_code")
            if isinstance(evidence.get("exit_code"), int)
            else None,
            bool(evidence.get("passed")),
        )
        if key in seen_checks:
            return
        seen_checks.add(key)
        checks.append(dict(evidence))

    if analysis is not None:
        for check in list(getattr(analysis, "passing_verifications", ()) or ()) + list(
            getattr(analysis, "failing_verifications", ()) or ()
        ):
            getter = getattr(check, "evidence", None)
            if callable(getter):
                try:
                    data = getter()
                except Exception:
                    data = None
                if isinstance(data, Mapping):
                    _add_check(data)
    for check in verification_checks or []:
        data = CheckEvidence.from_check(check).to_dict()
        _add_check(data)
    report.verification_commands = checks[-30:]

    # ── unverified risks & pre-existing failures ───────────────────────────
    risks: list[str] = []
    for risk in unverified_risks or []:
        text = str(risk).strip()
        if text and text not in risks:
            risks.append(text)
    if criteria_store is not None:
        for criterion in criteria_store.unmet_criteria():
            latest = criterion.latest_evidence()
            detail = ""
            if criterion.status == "failed" and latest is not None and latest.command:
                detail = f" (failing check: `{latest.command[:120]}` exit {latest.exit_code})"
            risk_line = f"criterion {criterion.id} is {criterion.status}: {criterion.text}{detail}"
            if risk_line not in risks:
                risks.append(risk_line)
    if analysis is not None:
        # Prefer active (not superseded by a later edit or passing check)
        # failures so fixing a failing test and re-running it green can still
        # reach VERIFIED. Fall back to ``failing_verifications`` for older /
        # duck-typed analysis objects that lack the property.
        active_failing = getattr(analysis, "active_failing_verifications", None)
        if isinstance(active_failing, (list, tuple)):
            failing = list(active_failing)
        else:
            failing = list(getattr(analysis, "failing_verifications", ()) or ())
        if failing:
            for check in failing[-3:]:
                label = str(getattr(check, "command", "") or getattr(check, "tool", ""))[:160]
                exit_code = getattr(check, "exit_code", None)
                risk_line = f"verification failed: `{label}` (exit {exit_code})"
                if risk_line not in risks:
                    risks.append(risk_line)
        if getattr(analysis, "has_code_edits", False) and not getattr(
            analysis, "has_verification_after_last_edit", False
        ):
            line = "code edits without passing verification after the last edit"
            if line not in risks:
                risks.append(line)
    if report.unfinished_todos:
        for todo in report.unfinished_todos[:8]:
            line = f"unfinished todo: {todo}"
            if line not in risks:
                risks.append(line)
        remaining_todos = len(report.unfinished_todos) - 8
        if remaining_todos > 0:
            line = f"unfinished todo: … and {remaining_todos} more"
            if line not in risks:
                risks.append(line)
    for finding in report.guard_findings:
        if str(finding.get("severity", "")).lower() != "high":
            continue
        kind = str(finding.get("kind") or finding.get("guard") or "guard")
        message = str(finding.get("message") or finding.get("detail") or "").strip()
        line = f"guard [{kind}]: {message}"
        if line not in risks:
            risks.append(line)
    if report.gate_exhausted and not risks:
        risks.append("verification gate exhausted before completion")
    if report.verifier_result:
        verdict = str(report.verifier_result.get("verdict") or "").upper()
        if verdict in ("NEEDS_FIX", "INSUFFICIENT_EVIDENCE"):
            line = f"verifier verdict: {verdict}"
            if line not in risks:
                risks.append(line)
    if blocker_report:
        blocker_type = blocker_report.get("blocker_type")
        if blocker_type:
            line = f"blocker reported: {blocker_type}"
            if line not in risks:
                risks.append(line)
    report.unverified_risks = risks
    report.pre_existing_failures = [
        str(item) for item in (pre_existing_failures or []) if str(item).strip()
    ]

    # ── token totals ───────────────────────────────────────────────────────
    if token_totals is not None:
        totals = dict(token_totals)
        report.token_totals = totals
        raw_tokens = totals.get("total_tokens")
        if isinstance(raw_tokens, (int, float)) and not isinstance(raw_tokens, bool):
            report.total_tokens = int(raw_tokens)
    if blocker_report:
        report.blocker_report = dict(blocker_report)
    report.status = (
        status if status in ("VERIFIED", "UNVERIFIED", "FAILED") else report.resolved_status
    )
    return report


# ---------------------------------------------------------------------------
# /plan resume state
# ---------------------------------------------------------------------------


def _session_dir_of(obj: Any) -> Path | None:
    """Best-effort session directory extraction.

    Accepts a ``kimi_cli.session.Session``, an SDK ``Session`` wrapper (which
    holds ``_cli.session``), a plain object with a Path ``dir`` attribute, or a
    ``str``/``Path`` directory. Returns ``None`` for anything else (including
    MagicMocks whose ``dir`` is not a real path).
    """
    if obj is None:
        return None
    if isinstance(obj, (str, Path)):
        text = str(obj).strip()
        return Path(text) if text else None
    candidates: list[Any] = []
    try:
        cli = getattr(obj, "_cli", None)
        inner = getattr(cli, "session", None) if cli is not None else None
        if inner is not None:
            candidates.append(inner)
    except Exception:
        pass
    candidates.append(obj)
    for cand in candidates:
        try:
            raw = getattr(cand, "dir", None)
        except Exception:
            raw = None
        if isinstance(raw, (str, Path)) and str(raw).strip():
            return Path(raw)
    return None


def _unwrap_state_session(obj: Any) -> Any | None:
    """Return the object owning ``.state`` (kimi_cli Session) when available."""
    if obj is None or isinstance(obj, (str, Path)):
        return None
    try:
        cli = getattr(obj, "_cli", None)
        inner = getattr(cli, "session", None) if cli is not None else None
        if inner is not None and isinstance(getattr(inner, "dir", None), (str, Path)):
            return inner
    except Exception:
        pass
    try:
        if hasattr(obj, "state") and isinstance(getattr(obj, "dir", None), (str, Path)):
            return obj
    except Exception:
        pass
    return None


def save_plan_resume_state(
    session_or_dir: Any,
    *,
    plan_session_id: str | None = None,
    plan_file: str | Path | None = None,
    requirement: str | None = None,
    stage: str | None = None,
    updated_at: float | None = None,
) -> bool:
    """Persist the /plan resume checkpoint (failure-isolated)."""
    try:
        now = updated_at if updated_at is not None else time.time()
        sess = _unwrap_state_session(session_or_dir)
        if sess is not None and callable(getattr(sess, "save_state", None)):
            state = getattr(sess, "state", None)
            if state is not None:
                current = getattr(state, "plan_resume", None)
                data: dict[str, Any] = {}
                if isinstance(current, PlanResumeState):
                    data = current.model_dump()
                elif isinstance(current, Mapping):
                    data = dict(current)
                if plan_session_id is not None:
                    data["plan_session_id"] = plan_session_id
                if plan_file is not None:
                    data["plan_file"] = str(plan_file)
                if requirement is not None:
                    data["requirement"] = str(requirement)
                if stage is not None:
                    data["stage"] = str(stage)
                data["updated_at"] = now
                state.plan_resume = PlanResumeState.model_validate(
                    {
                        "plan_session_id": data.get("plan_session_id"),
                        "plan_file": data.get("plan_file") or "",
                        "requirement": data.get("requirement") or "",
                        "stage": data.get("stage") or "planning",
                        "updated_at": data.get("updated_at"),
                    }
                )
                sess.save_state()
                return True
        session_dir = _session_dir_of(session_or_dir)
        if session_dir is None:
            return False
        state = load_session_state(session_dir)
        current = state.plan_resume
        data = (
            current.model_dump()
            if isinstance(current, PlanResumeState)
            else (dict(current) if isinstance(current, Mapping) else {})
        )
        if plan_session_id is not None:
            data["plan_session_id"] = plan_session_id
        if plan_file is not None:
            data["plan_file"] = str(plan_file)
        if requirement is not None:
            data["requirement"] = str(requirement)
        if stage is not None:
            data["stage"] = str(stage)
        data["updated_at"] = now
        state.plan_resume = PlanResumeState.model_validate(
            {
                "plan_session_id": data.get("plan_session_id"),
                "plan_file": data.get("plan_file") or "",
                "requirement": data.get("requirement") or "",
                "stage": data.get("stage") or "planning",
                "updated_at": data.get("updated_at"),
            }
        )
        save_session_state(state, session_dir)
        return True
    except Exception:
        return False


def load_plan_resume_state(session_or_dir: Any) -> PlanResumeState | None:
    """Load the persisted /plan resume checkpoint, if any (failure-isolated)."""
    try:
        sess = _unwrap_state_session(session_or_dir)
        if sess is not None:
            current = getattr(getattr(sess, "state", None), "plan_resume", None)
            if isinstance(current, PlanResumeState):
                return current
            if isinstance(current, Mapping) and current:
                return PlanResumeState.model_validate(dict(current))
        session_dir = _session_dir_of(session_or_dir)
        if session_dir is None:
            return None
        state = load_session_state(session_dir)
        return state.plan_resume
    except Exception:
        return None


def clear_plan_resume_state(session_or_dir: Any) -> bool:
    """Clear the persisted /plan resume checkpoint (failure-isolated)."""
    try:
        sess = _unwrap_state_session(session_or_dir)
        if sess is not None and callable(getattr(sess, "save_state", None)):
            state = getattr(sess, "state", None)
            if state is not None:
                state.plan_resume = None
                sess.save_state()
                return True
        session_dir = _session_dir_of(session_or_dir)
        if session_dir is None:
            return False
        state = load_session_state(session_dir)
        state.plan_resume = None
        save_session_state(state, session_dir)
        return True
    except Exception:
        return False


def _xxh64_hex(text: str) -> str:
    return xxhash.xxh64(text.encode("utf-8", errors="replace")).hexdigest()
