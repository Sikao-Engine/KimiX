from __future__ import annotations

import sys
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import orjson
import regex as re
import tomlkit
from kosong.chat_provider import ThinkingEffort
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    Field,
    PrivateAttr,
    SecretStr,
    ValidationError,
    field_serializer,
    model_validator,
)
from rapidfuzz import fuzz
from tomlkit.exceptions import TOMLKitError

from kimi_cli.exception import ConfigError
from kimi_cli.hooks.config import HookDef
from kimi_cli.llm import CustomProviderFeature, ModelCapability, ProviderType
from kimi_cli.share import get_share_dir
from kimi_cli.utils.logging import logger


class OAuthRef(BaseModel):
    """Reference to OAuth credentials stored outside the config file."""

    storage: Literal["keyring", "file"] = "file"
    """Credential storage backend."""
    key: str
    """Storage key to locate OAuth credentials."""


class OpenAISettings(BaseModel):
    """OpenAI Legacy provider-specific ``extra_body`` options."""

    thinking: bool = Field(
        default=True,
        description=(
            "If true, include the ``thinking`` key in the auto-generated "
            "``extra_body`` for ``openai_legacy`` providers."
        ),
    )
    reasoning: bool = Field(
        default=True,
        description=(
            "If true, include the ``reasoning`` key in the auto-generated "
            "``extra_body`` for ``openai_legacy`` providers."
        ),
    )
    chat_template_kwargs: bool = Field(
        default=True,
        description=(
            "If true, include the ``chat_template_kwargs`` key in the auto-generated "
            "``extra_body`` for ``openai_legacy`` providers."
        ),
    )


class LLMProvider(BaseModel):
    """LLM provider configuration."""

    type: ProviderType
    """Provider type"""
    base_url: str
    """API base URL"""
    api_key: SecretStr
    """API key"""
    env: dict[str, str] | None = None
    """Environment variables to set before creating the provider instance"""
    custom_headers: dict[str, str] | None = None
    """Custom headers to include in API requests"""
    reasoning_key: str | None = None
    """Message field name carrying reasoning content for OpenAI-compatible APIs.
    Applies to provider type ``openai_legacy``. Defaults to ``reasoning_content``
    when unset. Use an empty string to disable reasoning round-tripping."""
    openai_settings: OpenAISettings | None = None
    """OpenAI Legacy-specific ``extra_body`` options. Only used when the provider
    type is ``openai_legacy``."""
    oauth: OAuthRef | None = None
    """OAuth credential reference (do not store tokens here)."""
    _kimix_provider_dict: dict[str, Any] | None = PrivateAttr(default=None)
    """The raw provider dict this model was built from, when the caller kept it.

    ``kimix`` sets this so multi-account rotation can reach the ``api_key``
    array and ``_cached_index`` that the flattened ``LLMProvider`` schema
    cannot represent.  It is a private attribute: never serialized, never
    logged, and ``None`` for configs that came from a plain file.
    """

    @field_serializer("api_key", when_used="json")
    def dump_secret(self, v: SecretStr):
        return v.get_secret_value()


def _validate_supported_efforts(v: set[ThinkingEffort]) -> set[ThinkingEffort]:
    """Reject the special ``off`` value; it disables thinking rather than selecting an effort rank."""
    if "off" in v:
        raise ValueError("'off' is not a valid supported_efforts value")
    return v


#: Minimum token-level fuzzy ratio required for an alphabetic keyword token
#: to match a model-name token when an exact match is not available.
_FUZZY_TOKEN_THRESHOLD = 80

#: Tokenization pattern for model names and keyword phrases.
_KEYWORD_SPLIT_RE = re.compile(r"[^a-z0-9]+", flags=re.IGNORECASE)

#: (keywords, max_context_size, max_output). All keyword tokens must be present in
#: the tokenized model name; more specific entries must appear first.
_MODEL_DEFAULTS: list[tuple[tuple[str, ...], int, int | None]] = [
    # OpenAI GPT
    (("gpt-5.6", "sol"), 1_050_000, 128_000),
    (("gpt-5.5",), 1_050_000, 128_000),
    (("gpt-5.4", "mini"), 1_000_000, 65_536),
    (("gpt-5.4",), 1_000_000, 128_000),
    # Anthropic Claude
    (("claude", "opus", "5"), 1_000_000, 128_000),
    (("claude", "opus", "4.8"), 1_000_000, 128_000),
    (("claude", "sonnet", "5"), 1_000_000, 128_000),
    (("claude", "sonnet", "4.6"), 1_000_000, 64_000),
    (("claude", "haiku", "4.5"), 200_000, 64_000),
    # Google Gemini
    (("gemini", "3.6"), 1_048_576, 65_536),
    (("gemini", "3.5", "flash"), 1_048_576, 65_536),
    (("gemini", "3.1", "pro"), 1_048_576, 65_536),
    # Amazon Nova
    (("amazon", "nova", "2", "lite"), 1_000_000, 64_000),
    # DeepSeek
    (("deepseek", "v4", "pro"), 1_000_000, 384_000),
    (("deepseek", "v4", "flash"), 1_000_000, 384_000),
    # xAI Grok
    (("supergrok", "heavy"), 2_000_000, None),
    (("grok",), 2_000_000, None),
]


def _tokenize_model_name(name: str) -> list[str]:
    """Split a model name into lowercase alphanumeric tokens."""
    return [token for token in _KEYWORD_SPLIT_RE.split(name.lower()) if token]


def _keywords_match(keywords: tuple[str, ...], model_tokens: list[str]) -> bool:
    """Check whether all keyword tokens are present in the model tokens.

    Tokens are matched exactly when possible.  Alphabetic tokens that fail an
    exact match are compared with rapidfuzz; numeric/alphanumeric tokens (e.g.
    ``v4`` or ``3.5``) must match exactly so version numbers are not confused.
    """
    remaining = Counter(model_tokens)
    for keyword in keywords:
        for keyword_token in _tokenize_model_name(keyword):
            if remaining[keyword_token] > 0:
                remaining[keyword_token] -= 1
                continue

            if not keyword_token.isalpha():
                return False

            best_match: str | None = None
            best_score = -1.0
            for model_token, count in remaining.items():
                if count <= 0 or not model_token.isalpha():
                    continue
                score = fuzz.ratio(keyword_token, model_token)
                if score > best_score:
                    best_score = score
                    best_match = model_token

            if best_match is not None and best_score >= _FUZZY_TOKEN_THRESHOLD:
                remaining[best_match] -= 1
            else:
                return False
    return True


def _resolve_model_defaults(model_name: str) -> tuple[int, int | None] | None:
    """Return default ``(max_context_size, max_tokens)`` for a model name.

    Returns ``None`` when the model name does not match any known keyword set.
    Matching is token-based and tolerates different separators and minor typos
    in alphabetic keywords while keeping version numbers exact.
    """
    model_tokens = _tokenize_model_name(model_name)
    for keywords, context_size, max_output in _MODEL_DEFAULTS:
        if _keywords_match(keywords, model_tokens):
            return context_size, max_output
    return None


class LLMModel(BaseModel):
    """LLM model configuration."""

    model: str
    """Model name"""
    max_context_size: int | None = Field(default=None)
    """Maximum context size (unit: tokens). When unset, derived from the model name."""
    max_tokens: int | None = Field(default=None)
    """Maximum output tokens.

    When unset, derived from the model name or from ``max_context_size // 4``.
    """
    capabilities: set[ModelCapability] | None = None
    """Model capabilities"""
    display_name: str | None = None
    """Human-readable model name (sourced from the provider's models API when available)"""
    supported_efforts: Annotated[
        set[ThinkingEffort],
        AfterValidator(_validate_supported_efforts),
    ] = Field(
        default_factory=lambda: {"low", "medium", "high", "xhigh", "max"},
        description=(
            "Thinking effort levels this model accepts. "
            "Defaults to the full set. "
            "The special value ``\"off\"`` is not an effort rank and must not be included."
        ),
    )

    @model_validator(mode="after")
    def _derive_defaults(self) -> Self:
        """Derive ``max_context_size`` and ``max_tokens`` from the model name when unset.

        If ``max_context_size`` is explicitly provided but ``max_tokens`` is not,
        ``max_tokens`` is set to ``max_context_size // 4``.
        If the model name does not match any known keyword set, print an error and exit.
        """
        if not self.model:
            return self

        max_tokens_explicit = "max_tokens" in self.model_fields_set

        if self.max_context_size is None:
            resolved = _resolve_model_defaults(self.model)
            if resolved is None:
                print(
                    f"Error: Unknown model '{self.model}'. Cannot determine "
                    "max_context_size and max_tokens from the model name.",
                    file=sys.stderr,
                )
                sys.exit(1)
            default_context, default_output = resolved
            self.max_context_size = default_context
            if not max_tokens_explicit and self.max_tokens is None:
                self.max_tokens = default_output
        elif not max_tokens_explicit and self.max_tokens is None:
            self.max_tokens = self.max_context_size // 4

        return self

# None leaves direct SDK and wire clients in control of their own settings.
# CLI prompts select regular or goal mode for one async call tree, including
# provider retries and session restarts, without modifying shared Config objects.
cli_goal_mode: ContextVar[bool | None] = ContextVar("cli_goal_mode", default=None)


def verification_enabled(configured: bool) -> bool:
    """Resolve a verification control for the current prompt."""
    goal = cli_goal_mode.get()
    return configured if goal is None else goal


def goal_limit(configured: int, *, goal_default: int) -> int:
    """Use bounded follow-ups only for /goal or explicit SDK configuration."""
    goal = cli_goal_mode.get()
    if goal is None:
        return configured
    return (configured or goal_default) if goal else 0


# Tier for CLI /goal invocations: None (not a CLI goal), "light" (default /goal:
# options A+E), or "strict" (/goal:strict: options A+E+D+F).
cli_goal_tier: ContextVar[str | None] = ContextVar("cli_goal_tier", default=None)


def current_goal_tier() -> str | None:
    """Return the active CLI goal tier ('light', 'strict', or None)."""
    return cli_goal_tier.get()


def goal_strict_enabled() -> bool:
    """Whether the active prompt is running in /goal:strict mode."""
    return cli_goal_tier.get() == "strict"


class LoopControl(BaseModel):
    """Agent loop control configuration."""

    max_steps_per_turn: int = Field(
        default=15000,
        ge=1,
        validation_alias=AliasChoices("max_steps_per_turn", "max_steps_per_run"),
    )
    """Maximum number of steps in one turn"""
    max_retries_per_step: int = Field(default=5, ge=1)
    """Maximum number of retries in one step"""
    max_session_restarts: int = Field(default=3, ge=0, le=10)
    """Maximum number of automatic session restarts when step retries are
expected. Set to 0 to disable auto-restart entirely.
Default is 3."""
    subagent_min_summary_chars: int = Field(default=0, ge=0, le=10_000)
    """Minimum non-whitespace summary length (characters) a subagent must
return before a summary-continuation turn is requested. Default 0 disables
follow-ups. /goal requests a summary for an empty response."""
    reserved_context_size: int = Field(default=75_000, ge=1000)
    """Policy floor for free context space, used by the compaction trigger.

    The reservation that must stay free before the next request is
    ``max(output budget + safety margin, this floor, 5% of the window)``, never
    more than the window. The output budget is a *hard* constraint, this value
    is a preference. Because it is an absolute number it is clamped to 25% of
    the window — 75K is 37% of a 200K window but 7% of a 1M one, and an
    unclamped floor would silently make ``compaction_trigger_ratio`` inert on
    large windows. Tool-result growth is bounded where it is produced (tool
    output is truncated to what fits after the reserve) instead of being
    reserved here. Default is 75000."""

    compaction_soft_token_threshold: int = Field(default=0, ge=0)
    """Absolute-token compaction ceiling: 0 disables (percentage trigger only).

    When > 0, auto-compaction triggers as soon as the context reaches this many
    tokens, even while the percentage trigger
    (``compaction_trigger_ratio`` / reserve, computed from the window) is still
    far away on a large window.  It caps the per-request replay cost of long
    sessions: a 128K window no longer lets the prompt grow to ~96K before the
    first compaction, because every request re-sends the whole prompt
    (including cache reads).  Default 0 (disabled)."""

    compaction_large_window_cap: int = Field(default=0, ge=0)
    """Optional absolute token cap for large context windows (> 128K tokens).

    When > 0 and ``max_context_size > 128_000``, the auto-compaction threshold
    from ``compaction_threshold()`` is capped at this many tokens in addition
    to ``soft_token_threshold``. On windows <= 128K (or when 0, the default) it
    has no effect."""

    compaction_trigger_ratio: float = Field(default=0.8, ge=0.5, le=0.99)
    """Context usage ratio threshold for auto-compaction. Default is 0.8 (80%).

    Auto-compaction triggers at ``min(max_context_size *
    compaction_trigger_ratio, max_context_size - reserve)``: the ratio is the
    policy ceiling on usage, the reserve is the hard output constraint, and
    whichever is earlier wins. See ``reserved_context_size`` for the reserve
    derivation. The ratio only binds when the reserve leaves more than
    ``(1 - compaction_trigger_ratio)`` of the window free, so both knobs stay
    meaningful across window sizes."""

    compaction_cooldown_steps: int = Field(default=3, ge=0)
    """Steps to wait before retrying auto-compaction after an attempt that made
    no progress (the context stayed above the threshold and shrank by less than
    10%). Prevents paying for a full summarisation call on every step.
    Default is 3."""

    compaction_max_attempts_without_progress: int = Field(default=2, ge=1, le=10)
    """Consecutive no-progress compactions after which auto-compaction is
    suppressed until the context drops below the threshold again. The
    provider-overflow recovery path still force-compacts. Default is 2."""

    # ── Context-overflow recovery (DSH port) ──────────────────────────────
    context_overflow_retries: int = Field(default=1, ge=0, le=5)
    """Max number of force-compact-and-retry cycles after a provider-confirmed
    context-window-exceeded error, per step. 0 disables recovery.
    Default is 1."""
    context_overflow_preserve_depth: int = Field(default=1, ge=0, le=4)
    """Preserve depth used for the forced overflow compaction (bypasses the
    normal adaptive depth). Lower = more aggressive reduction.
    Default is 1."""
    context_overflow_force_threshold: bool = Field(default=True)
    """When true, overflow compaction bypasses ``should_auto_compact`` entirely
    (DSH context-overflow semantics: force one useful balanced reduction).
    Default is true."""

    # ── Durable compaction transaction ────────────────────────────────────
    compaction_ledger_enabled: bool = Field(default=True)
    """Persist compaction transactions (compaction_id, shadowed ranges/tokens)
    to the session ledger file. Default is true."""

    max_system_prompt_tokens: int = Field(default=4_000, ge=1_000)
    """Maximum token count for the system prompt. If the constructed prompt exceeds
    this budget, step memory and changed-files lists are truncated progressively.
    Default is 4_000."""
    max_preserved_messages: int = Field(default=2, ge=1, le=10)
    """Maximum number of recent user/assistant message pairs to preserve verbatim
    during context compaction. Default is 2."""
    min_preserved_messages: int = Field(default=1, ge=1, le=10)
    """Minimum number of recent user/assistant message pairs to preserve verbatim
    during context compaction. Default is 1."""
    adaptive_preserve_enabled: bool = Field(default=True)
    """When true, dynamically adjust preserve depth based on session signals
    (errors, tool calls, reasoning). Default is true."""

    # ── Memory durability ────────────────────────────────────────────────────

    todo_compact_injection_enabled: bool = Field(default=True)
    """When true, the active (unfinished) todo plan is deterministically
    appended to the context-compaction output under a stable header, so the
    plan survives summarization. Enabled by default in both prompt modes."""
    todo_compact_injection_max_items: int = Field(default=20, ge=1, le=100)
    """Maximum unfinished items re-injected into the compaction output.
    Default is 20."""
    todo_max_layers: int = Field(default=4, ge=1, le=8)
    """Maximum todo tree/stack depth (layers). push beyond this errors.
    Default 4."""

    verification_gate_enabled: bool = Field(default=False)
    """When true, a turn that ends with unfinished todos or unverified code
    edits is nudged to continue instead of finishing. Applies at the soul
    layer, so it covers CLI, server, subagent, and DAG/flow sessions.
    Default is false. The CLI enables this for /goal."""
    worker_guidance_enabled: bool = Field(default=True)
    """Include the concise workflow, retry and stopping instructions in
    the KimiX worker system prompt. Default true: the guidance is soft prompt
    text only (no gate, no forced continuation) and can be disabled for
    benchmark ablations. This setting is fixed for the session."""
    tool_guidance_enabled: bool = Field(default=True, description="Include concise dynamic # Tool guidance block in worker system prompt.")
    default_shell: Literal["pwsh", "powershell", "bash"] | None = Field(
        default=None,
        description="Optional shell override ('pwsh'/'powershell' or 'bash').",
    )
    allow_windows_powershell_fallback: bool = Field(
        default=False,
        description="Allow falling back to Windows PowerShell 5.1 when pwsh 7+ is unavailable on Windows.",
    )
    verification_gate_max_nudges: int = Field(default=2, ge=0, le=10)
    """Maximum number of verification-gate nudges per turn before the gate
    lets the turn finish anyway (deadlock prevention). Default is 2."""
    goal_max_iterations: int = Field(
        default=3,
        ge=1,
        validation_alias=AliasChoices(
            "goal_max_iterations",
            "max_goal_iterations",
            "goal_max_rounds",
            "max_goal_rounds",
            "goal_iterations",
            "goal_iterations_max",
        ),
    )
    """Maximum number of iterations /goal and /goal:strict run before giving
    up on an unverified goal. When a goal attempt fails or does not verify,
    the CLI tells the working session that the last goal is not done and asks
    it to continue, up to this many total attempts. Default is 3."""

    @property
    def max_goal_iterations(self) -> int:
        """Alias for :attr:`goal_max_iterations`."""
        return self.goal_max_iterations

    @max_goal_iterations.setter
    def max_goal_iterations(self, value: int) -> None:
        self.goal_max_iterations = value

    convergence_gate_enabled: bool = Field(default=False)
    """When true, a verification call that repeats an already-clean pass with
    no file edit in between is flagged as redundant: a stop directive is
    appended to its tool result, and after
    ``convergence_gate_max_redundant_verifications`` consecutive redundant
    steps the directive escalates to demand a text-only summary. Stops the
    "self-test already passed, keep verifying" tail that dominates long
    sessions (kimix_defection.md K-2/K-6). The gate is advisory only: it never
    ends the turn on the tool-calling step itself. Default is false."""
    convergence_gate_max_redundant_verifications: int = Field(default=2, ge=1, le=10)
    """Consecutive redundant-verification steps tolerated before the directive
    escalates to a text-only stop request. Default is 2."""
    exploration_nudge_steps: int = Field(default=0, ge=0, le=100)
    """Step budget for pre-edit exploration: after this many consecutive
    read-only steps without a single edit, a one-shot directive tells the model
    to stop exploring and make the change (then verify). 0 disables. Default 0."""
    non_interactive: bool = Field(default=False)
    """When true the run has no human at the terminal. Verification nudges
    and closing reminders are suppressed unless explicitly running /goal.
    Blocker reports stay off without a human. Populated at the CLI
    entrypoint (piped stdin / ``--non-interactive`` / ``KIMIX_NON_INTERACTIVE``)
    — never inferred via ``sys.stdin.isatty()`` inside the soul layer, so unit
    tests running under pytest keep interactive semantics. Default is false."""
    adaptive_retry_enabled: bool = Field(default=False)
    """When true, failing verification/tool results are classified
    and fed into the per-turn evidence-gated retry policy: repeating the same
    failing strategy emits a targeted recovery directive, and repeated
    distinct failed strategies emit a structured blocker report. Default false."""
    failure_retry_max_strategies: int = Field(default=3, ge=1, le=10)
    """Maximum number of distinct failed strategies per streak before the
    adaptive retry policy emits a structured blocker report and escalates.
    Default is 3."""

    # ── Trace-driven orchestration ────────────────────────────────
    routing_enabled: bool = Field(default=False)
    """When true, root turns classify the request profile and record
    a model-role routing decision (trivial/exploration -> fast role, standard
    -> primary, complex/high-risk -> strong role when configured). Always
    pass-through when only one provider is configured (zero regressions for
    single-model setups). Disabled by default to keep the selected provider."""
    capability_escalation_enabled: bool = Field(default=False)
    """When true, repeated distinct implementation_bug/verification
    failures (or a high-risk failure) escalate at most once per turn to a
    configured escalate/stronger model role, preserving working state and the
    failure analysis. Separate from transport/backup failover. Default false;
    never triggers unless a stronger role is configured."""
    capability_escalation_max_per_turn: int = Field(default=1, ge=1, le=1)
    """Maximum capability escalations per turn. Strictly bounded to 1."""
    adaptive_reasoning_enabled: bool = Field(default=False)
    """When true, per-step thinking_effort is computed from phase/risk/
    uncertainty and clamped to the model's supported_efforts. Default false
    (opt-in; preserves existing static thinking_effort behavior)."""
    adaptive_reasoning_default_effort: str = Field(
        default="medium", pattern="^(low|medium|high)$"
    )
    """Default thinking effort for standard steps when adaptive reasoning is
    enabled. Default medium."""
    adaptive_reasoning_max_effort: str = Field(
        default="high", pattern="^(low|medium|high)$"
    )
    """Ceiling for the per-step thinking effort chosen by adaptive reasoning.
    Default high. Piped input uses the same settings as interactive input."""
    specialist_review_enabled: bool = Field(default=False)
    """When true, risk-triggered specialist review (security, concurrency,
    schema, test coverage) runs pre-completion over changed files/diffs and
    produces structured findings. Default false."""
    specialist_review_agent_enabled: bool = Field(default=False)
    """When true (and specialist_review_enabled), also invoke the read-only
    (agent_readonly.json) reviewer agent for the targeted checklists.
    Failure-isolated. Default false."""
    cli_closing_reminder_rounds: int = Field(default=0, ge=0, le=5)
    """Deprecated no-op. CLI-layer closing reminders were removed; closing
    checks run exclusively via the soul-layer VerificationGate in /goal mode.
    Kept so existing config files continue to validate."""
    tool_loop_guard_enabled: bool = Field(default=True)
    """Detect repeated tool calls, cycles and identical failures in every mode.
    A repetition limit triggers bounded recovery. Enabled by default."""
    stream_loop_guard_enabled: bool = Field(default=True)
    """Detect runaway reasoning and output streams in every mode. The
    KIMIX_LOOP_DETECTION_ENABLED environment variable overrides this setting."""
    stream_loop_recovery_rounds: int = Field(default=2, ge=0, le=5)
    """Maximum in-turn recovery nudges after the LLM output (reasoning or text)
    enters an infinite repetition loop. The looping stream is aborted and its
    partial output discarded before each nudge; if the model still loops after
    this budget, the error propagates so callers can fail over to a backup
    provider. Defaults to two. Zero keeps detection active and fails fast."""
    identical_failure_warn_at: int = Field(default=3, ge=1, le=100)
    """Consecutive identical failing tool results (same call + error signature)
    before a targeted loop warning is appended to the tool result. A reasoning
    block never resets this ladder because an identical failure is not progress.
    Default is 3."""
    identical_failure_stop_at: int = Field(default=5, ge=1, le=100)
    """Consecutive identical failing tool results before the turn is force-stopped
    (loop recovery / escalation). Must be >= identical_failure_warn_at to warn
    before stopping. Default is 5."""

    compaction_decision_section_enabled: bool = Field(default=True)
    """When true, compaction summaries must include `## Decisions &
    Conclusions` and `## Verification Status` sections, so early-task
    decisions and verification state survive compaction. Default is true."""

    best_of_n_enabled: bool = Field(default=False)
    """When true, enable best-of-N sampling (same task sampled N times in
    isolated workspaces, then selected and applied). Default is false —
    enable after single-sample A/B results converge (P5)."""
    best_of_n: int = Field(default=4, ge=1, le=16)
    """Default number of parallel samples for best-of-N mode. Default is 4."""
    best_of_n_selector: str = Field(default="self_eval", pattern="^(self_eval|majority)$")
    """Default candidate selection strategy for best-of-N mode:
    'self_eval' (one model review call) or 'majority' (pairwise votes).
    Default is 'self_eval'."""

    # ── Retrieval features ────────────────────────────────────────
    repo_map_enabled: bool = Field(default=False)
    """When true, build a compact semantic repository map at session start
    and inject a <= ``repo_map_max_tokens`` summary. Default false
    (conservative: map building is opt-in; the repo map is always available
    through its API / code_intel tool)."""
    repo_map_max_tokens: int = Field(default=400, ge=100, le=2_000)
    """Token budget for the rendered repository map summary. Default 400."""
    git_context_enabled: bool = Field(default=True)
    """When true, inject a compact <= 250-token git orientation block
    (branch, dirty files, recent commits, diff stat) at the start of a new
    main-agent or explore session when inside a git repository. Default true."""
    read_cache_enabled: bool = Field(default=True)
    """When true, deduplicate cross-turn reads of unchanged files with a
    compact pointer instead of resending identical content. Cleared on
    compaction / context reset. Default true."""

    # ── Context pruning (smart history removal) ──────────────────────────────

    context_pruning_enabled: bool = Field(default=True)
    """When true, enable the context pruner to dynamically reclaim context
    space by removing historical information the LLM no longer needs,
    without harshly breaking the KV cache. Default is true."""

    prune_trigger_ratio: float = Field(default=0.70, ge=0.0, le=0.95)
    """Context usage ratio threshold for triggering a prune pass.
    Default is 0.70 (70%) — a session below this usage is left untouched so
    tool evidence stays visible and the prompt cache stays stable.
    Must be lower than ``compaction_trigger_ratio``."""

    prune_target_ratio: float = Field(default=0.55, ge=0.0, le=0.9)
    """Target context usage ratio after a prune pass.
    Default is 0.55 (55%) — a pass frees only ``trigger - target`` of the
    window (bounded by ``prune_max_fraction_per_pass`` and gated by
    ``prune_min_free_tokens``), never half of all tokens.
    Must not exceed ``prune_trigger_ratio``."""

    prune_stable_prefix_messages: int = Field(default=4, ge=1)
    """Number of initial messages to always keep as a stable cached prefix.
    Default is 4."""

    prune_min_cache_prefix_depth: int | None = Field(default=None, ge=0)
    """Cache-depth floor for the pruner's protected head (cache-03).
    ``None`` (default) derives a dynamic floor at each step that protects
    everything except the recent tail band
    (``len(history) - (prune_recent_messages_protected + 8)`` messages,
    which the provider re-computes for the next request anyway). A fixed
    positive value protects that many head messages unconditionally;
    ``0`` disables the floor (legacy behavior). Default is ``None``."""

    prune_cache_loss_penalty: float | None = Field(default=None, ge=0.0)
    """Cache-invalidation cost gate (cache-03): when set (>= 0.0), a prune
    pass is applied only if
    ``freed_tokens * (1 + prune_cache_loss_penalty) > cache_loss`` where
    ``cache_loss`` is the estimated token count between the earliest changed
    index and the tail (the portion of the provider KV prefix the pass
    invalidates). ``None`` (default) keeps the legacy behavior (no gate).
    Higher values bias toward preserving the cache; ``0`` requires freed
    space to strictly exceed the cache loss. Default is ``None``."""

    prune_recent_messages_protected: int = Field(default=6, ge=1)
    """Number of recent user/assistant turns (plus their tool messages)
    to protect from pruning. Default is 6."""

    prune_soft_token_threshold: int = Field(default=48_000, ge=0)
    """Absolute-token soft pruning trigger: even on large context windows where
    percentage usage stays below ``prune_trigger_ratio``, superseded reads /
    duplicate test outputs are pruned once total context tokens exceed this
    threshold (only Tier-B superseded candidates, savings floor 4k tokens,
    cooldown and cache-prefix floor still honored). 0 disables. Default 48000."""
    tool_output_max_bytes: int = Field(default=0, ge=0)
    """Absolute ceiling for a single inline tool result (bytes). 0 keeps the
    window-derived budget only. Workers pin this to 32 KiB (~8K tokens) so one
    huge grep/node dump can never exceed the compaction threshold on its own.
    Default 0."""
    prune_min_free_tokens: int = Field(default=2_000, ge=0)
    """Minimum token savings required to justify a prune pass.
    If the pass would free fewer tokens, it is skipped.
    Default is 2,000."""

    prune_cooldown_steps: int = Field(default=4, ge=1)
    """Minimum number of steps between consecutive prune passes.
    Default is 4."""

    prune_min_usage_growth: float = Field(default=0.05)
    """Minimum ratio of usage growth since the last prune to allow
    re-pruning. Default is 0.05 (5%)."""

    prune_max_fraction_per_pass: float = Field(default=0.5, ge=0.1, le=0.9)
    """Maximum fraction of effective tokens to prune in a single pass.
    Default is 0.5 (50%)."""

    # Tier A — ephemeral injected messages (primary, safest)
    prune_ephemeral_enabled: bool = Field(default=True)
    """When true, enable Tier A removal of consumed ephemeral messages.
    Default is true."""
    prune_ephemeral_notifications: bool = Field(default=True)
    """When true, drop consumed notification messages older than the
    recency window. Default is true."""
    prune_ephemeral_task_snapshots: bool = Field(default=True)
    """When true, keep only the most recent active-task snapshot and
    drop older ones. Default is true."""
    prune_ephemeral_dmail_notices: bool = Field(default=True)
    """When true, drop spent D-Mail notices once they are older than
    the turn they applied to. Default is true."""
    prune_ephemeral_checkpoint_markers: bool = Field(default=False)
    """When true, optionally drop CHECKPOINT markers. Default is false
    (keep them, since some flows correlate D-Mail by these)."""

    # Tier B — substantive content elision (escalation only)
    prune_substantive_enabled: bool = Field(default=True)
    """When true, enable Tier B elision of stale/oversized substantive
    content when Tier A is insufficient. Default is true."""
    prune_tool_output_min_tokens: int = Field(default=512, ge=64)
    """Minimum token count for a tool output to be considered oversized
    and eligible for elision. Default is 512."""

    # Tier C — micro-compress in place
    prune_micro_compress_enabled: bool = Field(default=False)
    """When true, re-run the deterministic ``micro_compress`` pipeline on
    stale surviving tool messages during the prune pass, shrinking redundant
    whitespace, prefixes, banners and repetition inside text that is
    otherwise kept verbatim. Default is false — Tier C mutates the
    LLM-visible history in place, which invalidates the provider-side
    KV/prompt cache prefix, so it is opt-in."""
    prune_micro_compress_min_saved_chars: int = Field(default=64, ge=1)
    """Minimum characters a message must save for Tier C to rewrite it.
    Default is 64 (~16 tokens)."""
    prune_elide_thinking: bool = Field(default=True)
    """When true, elide old reasoning (ThinkPart) content outside the
    recency window. Default is true."""
    prune_think_recent_protected: int | None = Field(default=None, ge=0)
    """Number of recent assistant turns whose ``ThinkPart`` reasoning stays
    verbatim during pruning. ``None`` (default) reuses
    ``prune_recent_messages_protected``. Workers may pin a smaller value (e.g.
    ``1``) so bulky stale reasoning is elided promptly while recent tool
    outputs remain protected."""
    prune_think_min_chars: int = Field(default=256, ge=64)
    """Minimum character length of an unencrypted ``ThinkPart`` before it is
    eligible for elision. Default is 256; workers may raise this (e.g. 1200)
    to avoid KV-cache churn from tiny reasoning snippets."""
    prune_soft_oversized_token_threshold: int | None = Field(default=None, ge=0)
    """Optional separate absolute-token threshold for Pass-2 ``oversized_output``
    / ``resolved_error`` elision during soft pruning. ``None`` (default) uses
    ``prune_soft_token_threshold``; ``0`` disables Pass 2 in soft mode. Setting
    a higher value (e.g. 48_000 while ``prune_soft_token_threshold`` is 12_000)
    lets thinking elision and superseded-read cleanup run early without
    destructively eliding unique file reads on medium contexts."""
    prune_dedupe_near_duplicates: bool = Field(default=True)
    """When true, detect and elide near-duplicate large blobs.
    Default is true."""

    prune_persist: bool = Field(default=False)
    """When true, persist prune operations to storage (Layer 2).
    Default is false — Layer 1 only (request-time pruning, history intact)."""
    prune_subagents: bool = Field(default=True)
    """When true, apply pruning to subagent sessions as well.
    Default is true."""

    # ── Efficiency Settings ─────────────────────
    # Feature 1: Tool Search & Extension Schema Deferral
    tool_search_deferral_enabled: bool = Field(default=True)
    """When true, defer MCP/plugin/external tool schemas when extension count
    or schema tokens exceed the deferral thresholds, exposing `tool_search`
    and `mcp_invoke` instead."""
    tool_search_deferral_min_tools: int = Field(default=64, ge=1)
    """Extension tool count threshold above which schemas are deferred."""
    tool_search_deferral_max_schema_tokens: int = Field(default=27_500, ge=512)
    """Hard schema token cap triggering extension deferral."""
    tool_search_deferral_max_schema_ratio: float = Field(default=0.15, ge=0.01, le=0.5)
    """Window-relative schema token ratio triggering extension deferral."""
    tool_search_catalog_max_tokens: int = Field(default=2_000, ge=200)
    """Token cap for the compact `<deferred-tools-catalog>` prompt block."""
    deferred_catalog_extensions_only: bool = Field(default=False)
    """When true, inject `<deferred-tools-catalog>` into the live system prompt
    only when MCP/plugin extension tools are deferred. Builtin second-class
    tools remain discoverable via `tool_search`'s description (their names are
    always listed there, and full descriptions/schemas are never leaked before
    `tool_search`). Default false (always render the catalog when any deferred
    tools exist)."""

    # Feature 2: Python PTC Mode
    ptc_enabled: bool = Field(default=True)
    """When true, allow `python(mode='ptc')` programmatic tool calling."""
    ptc_max_calls: int = Field(default=64, ge=1, le=512)
    """Maximum tool subcalls per single Python PTC script execution."""
    ptc_strict_sandbox: bool = Field(default=False)
    """When true, enforce AST sandbox validation on Python PTC scripts."""

    # Feature 3: Prefix-Cache Freeze & Skill Catalog Budgeting
    prefix_freeze_enabled: bool = Field(default=True)
    """When true, freeze `(system_prompt, tool_schemas)` within each cache
    window."""
    prefix_change_notices_enabled: bool = Field(default=True)
    """Send mid-window tool/skill changes as trailing messages to the model."""
    llm_notifications_enabled: bool = Field(default=False)
    """Append pending background notifications to model requests. Operator
    notifications and direct access to job output remain available separately."""
    skill_catalog_max_tokens: int = Field(default=1_200, ge=128)
    """Hard token cap for the rendered skill catalog in the system prompt."""
    skill_catalog_max_ratio: float = Field(default=0.02, ge=0.005, le=0.2)
    """Window-relative token ratio cap for the rendered skill catalog."""
    skill_description_max_chars: int = Field(default=120, ge=64)
    """Character cap per skill frontmatter description in the prompt catalog."""
    skill_catalog_include_builtin: bool = Field(default=True)
    """When false, omit builtin-scoped skills (`scope == "builtin"`) from the
    system prompt skill catalog while keeping project/user/extra skills.
    Default true."""

    # Feature 4: Asynchronous Compaction & Live Constraint Ledger
    async_compaction_enabled: bool = Field(default=True)
    """When true, start non-blocking background compaction at `async_compaction_soft_ratio`
    and swap the completed summary in at the next turn boundary."""
    async_compaction_soft_ratio: float = Field(default=0.9, ge=0.3, le=0.9)
    """Upper-bound context usage ratio (`L_soft`) for background async compaction.

    The actual trigger is ``min(this ratio * window, effective hard compaction
    threshold - safety margin)`` so the background pass starts shortly before the
    configured compaction boundary. Default 0.9 (with the default 0.8
    ``compaction_trigger_ratio``, the effective trigger is the hard threshold
    minus one safety margin — not a fixed 60% of the window)."""
    async_compaction_request_timeout_s: float = Field(default=300.0, ge=10.0, le=3_600.0)
    """Wall-clock bound for one background summarization request. A stalled
    provider connection is abandoned instead of pinning the background task."""
    async_compaction_preempt_cooldown_s: float = Field(default=60.0, ge=0.0, le=3_600.0)
    """Quiet period after a background compaction was preempted by an interactive
    request or timed out; prevents re-issuing the same bulk request every turn."""
    async_compaction_restart_cooldown_s: float = Field(default=120.0, ge=0.0, le=3_600.0)
    """Suppression window applied when the session had to restart (provider
    timeout / connection loss), so a recovering session never re-arms the bulk
    summarization that contributed to the failure."""
    async_compaction_await_ready_timeout_s: float = Field(default=2.0, ge=0.0, le=60.0)
    """How long the hard-limit path may wait for an in-flight background
    compaction to hand over its summary before falling back to a blocking
    compaction (previously a fixed 15 s stall per step)."""
    async_compaction_provider_role: str = Field(default="compaction")
    """`sub_providers` role used for the background summarization call. When the
    embedder declares such a provider it is used instead of the interactive LLM;
    `"off"`/`"none"`/`"interactive"` forces the interactive LLM."""
    compaction_max_summary_tokens: int = Field(default=25_000, ge=512)
    """Hard upper bound on compaction summary tokens (`min(0.2 * L_soft, cap)`)."""
    constraint_ledger_enabled: bool = Field(default=True)
    """When true, maintain a live working-state constraint ledger that survives
    compaction and is injected into dispatched subagents."""
    constraint_ledger_max_tokens: int = Field(default=500, ge=64, le=2_000)
    """Token cap for the injected active constraints block."""
    working_state_injection_enabled: bool = Field(default=True)
    """Append missing working-state evidence to a compaction summary.
    Evidence recording is independent of this setting. Enabled by default."""

    # Feature 4b: Durable content-addressed artifact store
    artifact_retention_days: int = Field(default=14, ge=1)
    """TTL (days) after which a durable artifact becomes eligible for LRU
    pruning. Active session artifacts are never deleted on atexit/cleanup.
    Default is 14."""
    artifact_max_session_bytes: int = Field(default=100 * 1024 * 1024, ge=1)
    """Preferred byte budget for artifacts kept per session; only expired
    artifacts are pruned to respect it (active artifacts are never deleted).
    Default is 100 MiB."""

    # Feature 5: Cross-Session Memory Extraction
    memory_extraction_enabled: bool = Field(default=True)
    """When true, extract durable cross-session notes during PostCompact and SessionEnd."""
    auto_memory_retrieval_enabled: bool = Field(default=False)
    """When true, relevant project memories / archived turns are automatically
    re-surfaced as a trailing ``<system-reminder>`` on the user turn at turn
    start and after compaction (never mutating the frozen system prompt)."""
    auto_memory_max_tokens: int = Field(default=350, ge=32, le=2_000)
    """Hard token cap for the auto-retrieved memory reminder block."""
    auto_memory_min_score: float = Field(default=1.0, ge=0.0)
    """Minimum relevance score for a memory hit to be injected."""
    auto_memory_top_k: int = Field(default=5, ge=1, le=20)
    """Maximum number of memory hits injected per retrieval."""

    # RepoMem Git-anchored memory convergence (H0-H4 anti-rot whitelist gated)
    repomem_session_snapshot_enabled: bool = Field(default=True)
    """When true and work_dir is a Git repo with an existing RepoMem DB, append a
    one-shot frozen ``fresh_only`` RepoMem snapshot to the system prompt before
    prefix freezing (never re-queried per turn)."""
    repomem_session_snapshot_max_tokens: int = Field(default=400, ge=64, le=1_500)
    """Token budget for the session-start RepoMem snapshot block."""
    repomem_auto_inject: Literal["off", "fresh_only", "with_drifted_warning"] = Field(
        default="fresh_only"
    )
    """Turn-start RepoMem ``<system-reminder>`` injection policy. ``fresh_only``
    injects only fresh active memories; ``with_drifted_warning`` also allows
    drifted memories tagged with an explicit warning and no stale body preview."""
    repomem_auto_hooks: bool = Field(default=False)
    """Opt-in automatic installation of lightweight RepoMem git hooks at session
    start (still honors ``auto_hooks=false`` in ``.git/repomem/config``)."""
    repomem_auto_distill_mode: Literal["off", "heuristic"] = Field(default="heuristic")
    """Session-end RepoMem candidate distillation mode. ``heuristic`` is a
    zero-LLM deterministic extractor producing ``draft`` memories only."""

    # ── Task token budget ────────────────────────────────────────────────
    task_token_budget: int | None = Field(default=None, ge=1)
    """Total input+output tokens allowed per task/turn (root, compaction and
    subagents included). ``None`` = unlimited. Default is None."""
    budget_soft_warning_ratio: float = Field(default=0.8, ge=0.1, le=0.99)
    """Budget ratio at which a single one-shot soft warning is emitted.
    Default is 0.8 (80%)."""
    budget_hard_stop_enabled: bool = Field(default=True)
    """When true, crossing 100% of a configured budget stops the turn after a
    structured checkpoint (budget_checkpoint.json + context checkpoint).
    Default is true."""
    budget_wrap_up_grace_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    """Non-interactive (task-scoped) runs only: extra budget granted once when
    the hard limit is first reached, expressed as a fraction of the budget, so
    the model can finish the edit it is in the middle of and run its
    verification instead of being truncated mid-repair. A second crossing of
    ``1 + grace`` (or ``budget_wrap_up_max_steps`` steps inside the grace
    window) hard-stops the run. 0 disables the grace window. Default 0.25."""
    budget_soft_escalation_steps: int = Field(default=2, ge=1, le=20)
    """Steps tolerated after the 80% soft warning before a one-shot wrap-up
    directive tells the model to stop exploring and only edit/verify. Default 2."""
    budget_wrap_up_max_steps: int = Field(default=4, ge=1, le=20)
    """Maximum steps allowed inside the non-interactive grace window before
    the run is hard-stopped regardless of the remaining grace tokens. Default 4."""

    @model_validator(mode="after")
    def validate_prune_ratios(self) -> Self:
        """Enforce: prune_target_ratio <= prune_trigger_ratio < compaction_trigger_ratio."""
        if not (self.prune_target_ratio <= self.prune_trigger_ratio < self.compaction_trigger_ratio):
            raise ValueError(
                f"Prune ratios must satisfy: prune_target_ratio ({self.prune_target_ratio}) <= "
                f"prune_trigger_ratio ({self.prune_trigger_ratio}) < "
                f"compaction_trigger_ratio ({self.compaction_trigger_ratio})"
            )
        return self


class ScopeConfig(BaseModel):
    """Workspace scope / access policy configuration."""

    outside_workspace_read: Literal["allow", "warn", "block"] = Field(
        default="allow",
        description=(
            "Policy for read/grep access to paths outside work_dir and "
            "additional_dirs. 'allow' keeps current behavior, 'warn' prepends "
            "an [out of work-dir] notice, 'block' returns a ToolError."
        ),
    )


class BackgroundConfig(BaseModel):
    """Background task runtime configuration."""

    max_running_tasks: int = Field(default=4, ge=1)
    read_max_bytes: int = Field(default=30_000, ge=1024)
    notification_tail_lines: int = Field(default=20, ge=1)
    notification_tail_chars: int = Field(default=3_000, ge=256)
    wait_poll_interval_ms: int = Field(default=500, ge=50)
    worker_heartbeat_interval_ms: int = Field(default=5_000, ge=100)
    worker_stale_after_ms: int = Field(default=15_000, ge=1000)
    kill_grace_period_ms: int = Field(default=2_000, ge=100)
    keep_alive_on_exit: bool = Field(
        default=False,
        description="Keep background tasks alive when CLI exits. Default: kill on exit.",
    )
    agent_task_timeout_s: int = Field(default=28800, ge=60)
    """Maximum runtime in seconds for a background agent task. Default: 28800 (8 hours)."""
    print_wait_ceiling_s: int = Field(default=3600, ge=1)
    """Hard ceiling for how long ``--print`` mode waits for background tasks before
    killing them and exiting. The effective wait is
    ``min(max(active_task.timeout_s or agent_task_timeout_s), print_wait_ceiling_s)``.
    Default: 3600 (1 hour)."""


class NotificationConfig(BaseModel):
    """Notification runtime configuration."""

    claim_stale_after_ms: int = Field(default=15_000, ge=1000)


class SearchConfig(BaseModel):
    """Search service configuration."""

    base_url: str
    """Base URL for the search service."""
    # Service flavour. ``"kimi"`` (the default) keeps the legacy Kimi search
    # HTTP call; ``"deepseek"`` targets the DeepSeek ``/v1/tools/search`` API.
    # When left unset, ``service_type`` also infers ``"deepseek"`` if the
    # ``base_url`` hostname contains ``deepseek``.
    type: Literal["kimi", "deepseek"] = "kimi"
    """Service flavour/provider type (defaults to the legacy ``kimi``)."""
    api_key: SecretStr
    """API key for the search service."""
    custom_headers: dict[str, str] | None = None
    """Custom headers to include in API requests."""
    oauth: OAuthRef | None = None
    """OAuth credential reference (do not store tokens here)."""

    @field_serializer("api_key", when_used="json")
    def dump_secret(self, v: SecretStr):
        return v.get_secret_value()


class FetchConfig(BaseModel):
    """Fetch service configuration."""

    base_url: str
    """Base URL for the fetch service."""
    # Service flavour. ``"kimi"`` (the default) keeps the legacy Kimi fetch
    # HTTP call (raw markdown body); ``"deepseek"`` targets the DeepSeek
    # ``/v1/tools/fetch`` API (JSON ``{"title", "content"}``). When left unset,
    # ``service_type`` also infers ``"deepseek"`` if the ``base_url`` hostname
    # contains ``deepseek``.
    type: Literal["kimi", "deepseek"] = "kimi"
    """Service flavour/provider type (defaults to the legacy ``kimi``)."""
    api_key: SecretStr
    """API key for the fetch service."""
    custom_headers: dict[str, str] | None = None
    """Custom headers to include in API requests."""
    oauth: OAuthRef | None = None
    """OAuth credential reference (do not store tokens here)."""

    @field_serializer("api_key", when_used="json")
    def dump_secret(self, v: SecretStr):
        return v.get_secret_value()


class WebConfig(BaseModel):
    """Web tools (search/extract) configuration."""

    backend: str | None = Field(default=None, description="Default web backend/provider name")
    search_backend: str | None = Field(default=None, description="Web search provider name")
    extract_backend: str | None = Field(default=None, description="Web extract provider name")
    extract_char_limit: int | None = Field(
        default=None,
        ge=2000,
        le=500_000,
        description="Per-page char budget for web_extract (default 15000)",
    )


class Services(BaseModel):
    """Services configuration."""

    search: SearchConfig | None = None
    """Search service configuration."""
    fetch: FetchConfig | None = None
    """Fetch service configuration."""


class MCPClientConfig(BaseModel):
    """MCP client configuration."""

    tool_call_timeout_ms: int = 60000
    """Timeout for tool calls in milliseconds."""


class MCPConfig(BaseModel):
    """MCP configuration."""

    client: MCPClientConfig = Field(
        default_factory=MCPClientConfig, description="MCP client configuration"
    )


class Config(BaseModel):
    """Main configuration structure."""

    is_from_default_location: bool = Field(
        default=False,
        description="Whether the config was loaded from the default location",
        exclude=True,
    )
    source_file: Path | None = Field(
        default=None,
        description="Path to the loaded config file. None when loaded from --config text.",
        exclude=True,
    )
    default_thinking: bool = Field(default=False, description="Default thinking mode")
    default_yolo: bool = Field(default=False, description="Default yolo (auto-approve) mode")
    subagent: bool = Field(
        default=True,
        description="Whether subagent tools are enabled for this session",
    )
    custom_provider_feature: CustomProviderFeature | None = Field(
        default=None,
        description=(
            "Provider-specific request/header profile for custom relays. "
            "'opencode': identify the session like Hermes Agent on OpenCode Zen/Go "
            "relays (sending Hermes Agent attribution headers and a stable "
            "x-opencode-session header, and omitting Kimi CLI headers). "
            "'command_code': send a stable per-conversation CommandCode-Session-Id "
            "header required by Command Code's Provider API."
        ),
    )
    default_editor: str = Field(
        default="",
        description="Default external editor command (e.g. 'vim', 'code --wait')",
    )
    theme: Literal["dark", "light"] = Field(
        default="dark",
        description="Terminal color theme. Use 'light' for light terminal backgrounds.",
    )
    show_thinking_stream: bool = Field(
        default=False,
        description=(
            "If true, stream the raw reasoning text into the live area as the "
            "model produces it. Default false: reasoning is collapsed to a "
            "compact 'thinking...' indicator that prints one liveness dot every "
            "few seconds and ends with a one-line token summary, so long "
            "reasoning never floods the terminal and never looks stuck."
        ),
    )
    model: LLMModel | None = Field(
        default=None, description="Active LLM model configuration"
    )
    provider: LLMProvider | None = Field(
        default=None, description="Active LLM provider configuration"
    )
    loop_control: LoopControl = Field(default_factory=LoopControl, description="Agent loop control")
    scope: ScopeConfig = Field(default_factory=ScopeConfig, description="Workspace scope policy")
    background: BackgroundConfig = Field(
        default_factory=BackgroundConfig, description="Background task configuration"
    )
    notifications: NotificationConfig = Field(
        default_factory=NotificationConfig, description="Notification configuration"
    )
    services: Services = Field(default_factory=Services, description="Services configuration")
    web: WebConfig = Field(default_factory=WebConfig, description="Web tools configuration")
    mcp: MCPConfig = Field(default_factory=MCPConfig, description="MCP configuration")
    hooks: list[HookDef] = Field(default_factory=list, description="Hook definitions")  # pyright: ignore[reportUnknownVariableType]
    merge_all_available_skills: bool = Field(
        default=True,
        description=(
            "Merge skills from all existing brand directories (kimi/claude/codex) "
            "instead of using only the first one found. Defaults to true so users "
            "who keep skills in multiple brand directories see everything out of "
            "the box; set to false to restore the first-match-only behaviour."
        ),
    )
    extra_skill_dirs: list[str] = Field(
        default_factory=list,
        description=(
            "Extra directories to discover skills from, added on top of the "
            "built-in / user / project locations. Each entry may be an absolute "
            "path, ``~``-prefixed (expanded against $HOME), or relative to the "
            "project root (the nearest ``.git`` directory above the work dir). "
            "Missing paths are silently skipped."
        ),
    )
    # LLM override settings
    max_tokens: int | None = Field(default=384_000, description='LLM max output tokens')
    temperature: float | None = Field(default=None, description='LLM Temperature')
    top_p: float | None = Field(default=None, description='LLM top_p')
    top_k: int | None = Field(default=None, description='LLM top_k')
    thinking_effort: Literal["off", "low", "medium", "high", "xhigh", "max"] | None = Field(default=None, description='LLM thinking effort')

    # Runtime-only shared task token ledger (set by kimix when spawning a
    # child session so its calls roll up into the parent task ledger).
    _shared_token_ledger: Any = PrivateAttr(default=None)
    _token_ledger_agent_id: str | None = PrivateAttr(default=None)
    _token_ledger_call_kind: str | None = PrivateAttr(default=None)

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_opencode(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "opencode" not in data:
            return data
        updated = dict(data)
        legacy_opencode = updated.pop("opencode")
        if updated.get("custom_provider_feature") is None and legacy_opencode is True:
            updated["custom_provider_feature"] = CustomProviderFeature.OPENCODE
        return updated

    @model_validator(mode="after")
    def validate_model(self) -> Self:
        if self.model is not None and self.provider is None:
            raise ValueError("Active model configured without a provider")
        # A non-"off" `thinking_effort` implies thinking mode should be on by
        # default. Configs like `C:/dev/ds_cmdcode.json` set
        # `thinking_effort: "high"` + `capabilities: ["thinking"]` and expect
        # reasoning output without also writing `default_thinking: true`.
        # An explicit `default_thinking` value always wins.
        if (
            "default_thinking" not in self.model_fields_set
            and self.thinking_effort not in (None, "off")
        ):
            self.default_thinking = True
        return self

    @model_validator(mode="after")
    def sync_max_tokens_from_model(self) -> Self:
        """When top-level ``max_tokens`` is not explicitly set, inherit it from the model.

        This keeps the runtime output budget (used by both the LLM API and the
        compaction heuristics) consistent with the configured model's limits.
        """
        if (
            "max_tokens" not in self.model_fields_set
            and self.model is not None
            and self.model.max_tokens is not None
        ):
            self.max_tokens = self.model.max_tokens
        return self


def get_config_file() -> Path:
    """Get the configuration file path."""
    return get_share_dir() / "config.toml"


def get_default_config() -> Config:
    """Get the default configuration."""
    return Config()


def load_config(config_file: Path | None = None) -> Config:
    """
    Load configuration from config file.
    If the config file does not exist, create it with default configuration.

    Args:
        config_file (Path | None): Path to the configuration file. If None, use default path.

    Returns:
        Validated Config object.

    Raises:
        ConfigError: If the configuration file is invalid.
    """
    default_config_file = get_config_file().expanduser().resolve(strict=False)
    if config_file is None:
        config_file = default_config_file
    config_file = config_file.expanduser().resolve(strict=False)
    is_default_config_file = config_file == default_config_file
    logger.debug("Loading config from file: {file}", file=config_file)

    # If the user hasn't provided an explicit config path, migrate legacy JSON config once.
    if is_default_config_file and not config_file.exists():
        _migrate_json_config_to_toml()

    if not config_file.exists():
        config = get_default_config()
        logger.debug("No config file found, creating default config: {config}", config=config)
        save_config(config, config_file)
        config.is_from_default_location = is_default_config_file
        config.source_file = config_file
        return config

    try:
        config_text = config_file.read_text(encoding="utf-8")
        if config_file.suffix.lower() == ".json":
            data = orjson.loads(config_text)
        else:
            data = tomlkit.loads(config_text)
        config = Config.model_validate(data)
    except orjson.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in configuration file {config_file}: {e}") from e
    except TOMLKitError as e:
        raise ConfigError(f"Invalid TOML in configuration file {config_file}: {e}") from e
    except ValidationError as e:
        raise ConfigError(f"Invalid configuration file {config_file}: {e}") from e
    config.is_from_default_location = is_default_config_file
    config.source_file = config_file
    return config


def load_config_from_string(config_string: str) -> Config:
    """
    Load configuration from a TOML or JSON string.

    Args:
        config_string (str): TOML or JSON configuration text.

    Returns:
        Validated Config object.

    Raises:
        ConfigError: If the configuration text is invalid.
    """
    if not config_string.strip():
        raise ConfigError("Configuration text cannot be empty")

    json_error: orjson.JSONDecodeError | None = None
    try:
        data = orjson.loads(config_string)
    except orjson.JSONDecodeError as exc:
        json_error = exc
        data = None

    if data is None:
        try:
            data = tomlkit.loads(config_string)
        except TOMLKitError as toml_error:
            raise ConfigError(
                f"Invalid configuration text: {json_error}; {toml_error}"
            ) from toml_error

    try:
        config = Config.model_validate(data)
    except ValidationError as e:
        raise ConfigError(f"Invalid configuration text: {e}") from e
    config.is_from_default_location = False
    config.source_file = None
    return config


def save_config(config: Config, config_file: Path | None = None):
    """
    Save configuration to config file.

    Args:
        config (Config): Config object to save.
        config_file (Path | None): Path to the configuration file. If None, use default path.
    """
    config_file = config_file or get_config_file()
    logger.debug("Saving config to file: {file}", file=config_file)
    config_file.parent.mkdir(parents=True, exist_ok=True)
    config_data = config.model_dump(mode="json", exclude_none=True)
    with open(config_file, "w", encoding="utf-8") as f:
        if config_file.suffix.lower() == ".json":
            f.write(orjson.dumps(config_data, option=orjson.OPT_INDENT_2).decode('utf-8'))
        else:
            f.write(tomlkit.dumps(config_data))  # type: ignore[reportUnknownMemberType]


def _migrate_json_config_to_toml() -> None:
    old_json_config_file = get_share_dir() / "config.json"
    new_toml_config_file = get_share_dir() / "config.toml"

    if not old_json_config_file.exists():
        return
    if new_toml_config_file.exists():
        return

    logger.info(
        "Migrating legacy config file from {old} to {new}",
        old=old_json_config_file,
        new=new_toml_config_file,
    )

    try:
        with open(old_json_config_file, encoding="utf-8") as f:
            data = orjson.loads(f.read())
        config = Config.model_validate(data)
    except orjson.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in legacy configuration file: {e}") from e
    except ValidationError as e:
        raise ConfigError(f"Invalid legacy configuration file: {e}") from e

    # Write new TOML config, then keep a backup of the original JSON file.
    save_config(config, new_toml_config_file)
    backup_path = old_json_config_file.with_name("config.json.bak")
    old_json_config_file.replace(backup_path)
    logger.info("Legacy config backed up to {file}", file=backup_path)
