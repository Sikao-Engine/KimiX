from __future__ import annotations

import contextlib
import inspect
import sys
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pydantic
from jinja2 import Environment as JinjaEnvironment
from jinja2 import FileSystemLoader, StrictUndefined, TemplateError, UndefinedError

from kaos.path import KaosPath
from kimi_cli.agentspec import load_agent_spec
from kimi_cli.approval_runtime import ApprovalRuntime
from kimi_cli.auth.oauth import OAuthManager
from kimi_cli.background import BackgroundTaskManager
from kimi_cli.config import Config
from kimi_cli.exception import MCPConfigError, SystemPromptTemplateError
from kimi_cli.llm import LLM
from kimi_cli.notifications import NotificationManager
from kimi_cli.session import Session
from kimi_cli.skill import (
    ScopedSkillsRoot,
    Skill,
    SkillRootsLoader,
    discover_skills_from_roots,
    format_skills_for_prompt,
    index_skills,
    resolve_skills_roots,
)
from kimi_cli.soul.approval import Approval, ApprovalState
from kimi_cli.soul.denwarenji import DenwaRenji
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.subagents.models import AgentTypeDefinition, ToolPolicy
from kimi_cli.subagents.registry import LaborMarket
from kimi_cli.subagents.store import SubagentStore
from kimi_cli.utils.environment import (
    Environment,
    configured_agent_shell_name,
    resolve_effective_shell_preference,
    resolve_platform_shell_name,
)
from kimi_cli.utils.logging import logger
from kimi_cli.utils.path import is_within_directory
from kimi_cli.vfs import VFS
from kimi_cli.wire.root_hub import RootWireHub
from kosong.tooling import Toolset

if TYPE_CHECKING:
    from fastmcp.mcp_config import MCPConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class BuiltinSystemPromptArgs:
    """Builtin system prompt arguments."""

    KIMI_WORK_DIR: KaosPath
    """The merged content of AGENTS.md files (from project root to work_dir)."""
    KIMI_SKILLS: str
    """Formatted information about available skills."""
    KIMI_OS: str
    """The operating system kind, e.g. 'Windows', 'macOS', 'Linux'."""
    KIMI_SHELL: str = ""
    """Platform default shell tool name: 'pwsh' on Windows, 'bash' elsewhere.

    Auto-derived from ``KIMI_OS`` when not supplied explicitly so existing
    callers constructing ``BuiltinSystemPromptArgs(KIMI_WORK_DIR=...,
    KIMI_SKILLS=..., KIMI_OS=...)`` keep working and template references to
    ``${KIMI_SHELL}`` render platform-appropriately.
    """

    def __post_init__(self) -> None:
        if not self.KIMI_SHELL:
            object.__setattr__(
                self, "KIMI_SHELL", resolve_platform_shell_name(self.KIMI_OS)
            )


def render_skill_catalog_for_runtime(
    runtime: Runtime, *, skill_tool_deferred: bool | None = None
) -> str:
    """Render ``runtime.skills`` using the configured startup catalog budget."""
    lc = runtime.config.loop_control
    include_builtin = bool(getattr(lc, "skill_catalog_include_builtin", True))
    skills = list(runtime.skills.values())
    if not include_builtin:
        skills = [s for s in skills if getattr(s, "scope", None) != "builtin"]
        if not skills:
            return ""
    max_ctx = runtime.llm.max_context_size if runtime.llm is not None else None
    max_budget = lc.skill_catalog_max_tokens
    if max_ctx:
        max_budget = min(int(max_ctx * lc.skill_catalog_max_ratio), max_budget)
    usage_scores = None
    if runtime.skill_usage_store is not None:
        try:
            usage_scores = runtime.skill_usage_store.scores()
        except Exception:  # noqa: BLE001 — usage ranking is best-effort
            pass
    deferred = (
        bool(getattr(runtime, "skill_tool_deferred", False))
        if skill_tool_deferred is None
        else skill_tool_deferred
    )
    try:
        return format_skills_for_prompt(
            skills,
            max_context_size=max_ctx,
            max_budget_tokens=max(128, max_budget),
            max_description_chars=lc.skill_description_max_chars,
            usage_scores=usage_scores,
            skill_tool_deferred=deferred,
        )
    except TypeError:
        # Compatibility for tests monkeypatching the 1-arg formatter.
        return format_skills_for_prompt(skills)


def refresh_runtime_skill_catalog(
    runtime: Runtime, *, skill_tool_deferred: bool | None = None
) -> None:
    """Recompute ``builtin_args.KIMI_SKILLS`` from ``runtime.skills`` (failure-isolated)."""
    try:
        text = render_skill_catalog_for_runtime(
            runtime, skill_tool_deferred=skill_tool_deferred
        )
        runtime.builtin_args = replace(runtime.builtin_args, KIMI_SKILLS=text or "")
    except Exception:  # noqa: BLE001 — catalog refresh must never break a turn
        logger.debug("Failed to refresh skill catalog", exc_info=True)


@dataclass(slots=True, kw_only=True)
class Runtime:
    """Agent runtime."""

    config: Config
    oauth: OAuthManager
    llm: LLM | None  # we do not freeze the `Runtime` dataclass because LLM can be changed
    session: Session
    builtin_args: BuiltinSystemPromptArgs
    denwa_renji: DenwaRenji
    approval: Approval
    labor_market: LaborMarket
    environment: Environment
    notifications: NotificationManager
    background_tasks: BackgroundTaskManager
    skills: dict[str, Skill]
    additional_dirs: list[KaosPath]
    skills_dirs: list[KaosPath]
    skill_roots_loader: SkillRootsLoader | None = None
    """Resolve current skill roots when the skill tool refreshes its index."""
    skill_tool_deferred: bool = False
    """Whether the `skill` tool is withheld/second-class (use `read` on SKILL.md paths)."""
    subagent_store: SubagentStore | None = None
    approval_runtime: ApprovalRuntime | None = None
    root_wire_hub: RootWireHub | None = None
    subagent_id: str | None = None
    subagent_type: str | None = None
    role: Literal["root", "subagent"] = "root"
    ui_mode: str = "shell"
    resumed: bool = False
    read_only: bool = False
    """When True, the agent is restricted to read-only tools. Write tools are blocked."""
    hook_engine: Any = None
    """HookEngine instance, set by KimiCLI after soul creation."""

    current_prompt: str | None = None
    """The current user prompt string, set by prompt_async before each prompt.
    Consumed by the todo tool (ALL_DONE_REMINDER) to inject the original
    request into its all-done review message.
    """
    broadcast_endpoint: str = field(default_factory=lambda: uuid.uuid4().hex)
    """Identity of this agent session on the work directory's broadcast bus.

    One id per ``Runtime`` (hence per agent session: the root and each subagent
    get their own, because ``copy_for_subagent`` builds a fresh ``Runtime``).
    The ``broadcast`` tool tags its publishes with it and each session's poller
    skips only its own tag, so a subagent still receives its parent's messages
    while never reading its own back.  See ``kimi_cli.tools.broadcast.hub``.
    """
    skill_usage_store: Any = None
    """Exponentially decayed skill usage store shared across sessions."""
    constraint_ledger: Any = None
    """Live working-state constraint ledger (subagents receive a scoped
    copy-on-write view that inherits parent entries read-only)."""
    artifact_store: Any = None
    """Durable content-addressed artifact store (``<session.dir>/artifacts``)."""
    working_state_store: Any = None
    """Structured persistent working state (``<session.dir>/working_state.json``,
    scoped to the subagent directory for child runtimes)."""
    history_index: Any = None
    """Attached HistoryIndex for on-demand archived turn recall."""
    memory_store: Any = None
    """Cross-session APSW persistent memory store."""
    on_recall_ref: Callable[[str], None] | None = None
    """Callback invoked when `recall(prune_ref=...)` restores an elided output."""
    on_skills_changed: Callable[[str], None] | None = None
    """Callback invoked when dynamic skill discovery detects mid-session changes."""
    llm_request_gate: Any = None
    """Shared foreground/background LLM request gate (see ``request_gate``).
    One gate per conversation tree: the root session and every subagent runtime
    copy share it, so a subagent's background compaction can never steal the
    provider slot from an interactive request.
    """
    token_ledger: Any = None
    """Shared per-task token ledger (see ``soul.token_ledger``).

    Created from ``<session.dir>/token_ledger.jsonl`` for a root session and
    shared (same object) with every subagent runtime copy and kimix-spawned
    child session, so all calls land in the root task ledger.
    """
    token_ledger_agent_id: str | None = None
    """Ledger ``agent_id`` tag for kimix-spawned child sessions."""
    token_ledger_call_kind: str | None = None
    """Ledger call-kind override for child sessions (e.g. ``subagent``)."""
    soul: Any = None
    """The ``KimiSoul`` owning this runtime, set when the soul is constructed.

    Tools that answer a question from the parent/main agent while that agent
    is suspended in a tool call (the subagent ``ask`` bridge) need the owning
    soul's context and provider; the runtime carries them without importing
    ``KimiSoul`` (which imports this module).
    """
    _kx_toolset: Any = field(default=None, repr=False, compare=False)
    """Fully populated ``KimiToolset`` attached by ``load_agent`` so session-start
    system prompt rendering can inspect first-class tool schemas."""
    agent_shell_preference: str | None = field(default=None, repr=False, compare=False)
    """Per-session ``agent_spec.shell`` recorded by ``load_agent`` before
    ``load_tools`` so ``Bash``/``Powershell`` constructors and shell policy
    resolution see the active manifest's shell preference."""

    def __post_init__(self) -> None:
        if self.subagent_store is None:
            self.subagent_store = SubagentStore(self.session)
        if self.root_wire_hub is None:
            self.root_wire_hub = RootWireHub()
        if self.approval_runtime is None:
            self.approval_runtime = ApprovalRuntime()
        self.approval_runtime.bind_root_wire_hub(self.root_wire_hub)
        self.approval.set_runtime(self.approval_runtime)
        self.background_tasks.bind_runtime(self)
        if self.llm_request_gate is None:
            from kimi_cli.soul.request_gate import LLMRequestGate

            self.llm_request_gate = LLMRequestGate()

    @staticmethod
    async def create(
        config: Config,
        oauth: OAuthManager,
        llm: LLM | None,
        session: Session,
        yolo: bool,
        afk: bool = False,
        runtime_afk: bool = False,
        skills_dirs: list[KaosPath] | None = None,
    ) -> Runtime:
        environment = await Environment.detect()

        async def load_skill_roots() -> list[ScopedSkillsRoot]:
            return await resolve_skills_roots(
                session.work_dir,
                skills_dirs=skills_dirs,
                merge_brands=config.merge_all_available_skills,
                extra_skill_dirs=config.extra_skill_dirs or None,
            )

        # Discover and format skills (grouped by scope for the system prompt).
        # Keep the loader so the skill tool can also find roots created later.
        scoped_roots = await load_skill_roots()
        # Canonicalize so symlinked skill directories match resolved paths
        skills_roots_canonical = [s.root.canonical() for s in scoped_roots]
        skills = await discover_skills_from_roots(scoped_roots)
        skills_by_name = index_skills(skills)
        logger.info("Discovered {count} skill(s)", count=len(skills))
        from kimi_cli.skill.usage import SkillUsageStore
        from kimi_cli.soul.constraint_ledger import ConstraintLedger

        skill_usage_store = SkillUsageStore.default()
        lc = config.loop_control
        # The skill catalog is rendered via ``refresh_runtime_skill_catalog`` once
        # the Runtime exists (below), so startup and mid-session refreshes share
        # one budget/ranking code path.
        constraint_ledger = ConstraintLedger.for_session(
            session.dir,
            enabled=lc.constraint_ledger_enabled,
        )
        try:
            setattr(session, "constraint_ledger", constraint_ledger)
        except Exception:  # noqa: BLE001 — non-critical attribute attachment
            pass
        # Durable artifact store + structured working state (failure-isolated).
        artifact_store: Any = None
        try:
            from kimi_cli.soul.artifact_store import configure_artifact_store

            artifact_store = configure_artifact_store(
                session,
                retention_days=getattr(lc, "artifact_retention_days", 14),
                max_session_bytes=getattr(
                    lc, "artifact_max_session_bytes", 100 * 1024 * 1024
                ),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to initialize artifact store for session {sid}: {err}",
                sid=session.id,
                err=exc,
            )
            artifact_store = None
        working_state_store: Any = None
        try:
            from kimi_cli.soul.working_state import WorkingStateStore

            working_state_store = WorkingStateStore.for_session(session)
            if isinstance(getattr(session, "custom_data", None), dict):
                session.custom_data["_working_state_store"] = working_state_store
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to initialize working state for session {sid}: {err}",
                sid=session.id,
                err=exc,
            )
            working_state_store = None
        # Cross-session memory store, opened once per session so
        # turn-start auto-retrieval and SessionEnd extraction share one handle.
        memory_store: Any = None
        try:
            from kimi_cli.memory.store import MemoryStore

            memory_store = MemoryStore()
        except Exception as exc:  # noqa: BLE001 — memory must never break startup
            logger.warning(
                "Failed to open cross-session memory store for session {sid}: {err}",
                sid=session.id,
                err=exc,
            )
            memory_store = None
        # Restore additional directories from session state, pruning stale entries
        additional_dirs: list[KaosPath] = []
        pruned = False
        valid_dir_strs: list[str] = []
        for dir_str in session.state.additional_dirs:
            d = KaosPath(dir_str).canonical()
            if await d.is_dir():
                additional_dirs.append(d)
                valid_dir_strs.append(dir_str)
            else:
                logger.warning(
                    "Additional directory no longer exists, removing from state: {dir}",
                    dir=dir_str,
                )
                pruned = True
        if pruned:
            session.state.additional_dirs = valid_dir_strs
            session.save_state()

        # Merge invocation flags with persisted session state.
        effective_yolo = yolo or session.state.approval.yolo
        if afk and not session.state.approval.afk:
            session.state.approval.afk = True
            session.save_state()
        saved_actions = set(session.state.approval.auto_approve_actions)

        def _on_approval_change() -> None:
            session.state.approval.yolo = approval_state.yolo
            session.state.approval.afk = approval_state.afk
            session.state.approval.auto_approve_actions = set(approval_state.auto_approve_actions)
            session.save_state()

        approval_state = ApprovalState(
            yolo=effective_yolo,
            afk=session.state.approval.afk,
            runtime_afk=runtime_afk,
            auto_approve_actions=saved_actions,
            on_change=_on_approval_change,
        )
        notifications = NotificationManager(
            session.context_file.parent / "notifications",
            config.notifications,
        )
        from kimi_cli.soul.token_ledger import TaskTokenLedger

        shared_ledger = getattr(config, "_shared_token_ledger", None)
        if isinstance(shared_ledger, TaskTokenLedger):
            token_ledger = shared_ledger
            ledger_agent_id = getattr(config, "_token_ledger_agent_id", None)
            ledger_call_kind = getattr(config, "_token_ledger_call_kind", None)
        else:
            try:
                token_ledger = TaskTokenLedger.restore(
                    session.dir / "token_ledger.jsonl",
                    root_session_id=session.id,
                )
            except Exception as exc:  # noqa: BLE001 — ledger must never break init
                logger.warning(
                    "Failed to initialize task token ledger for session {sid}: {err}; "
                    "falling back to an in-memory ledger",
                    sid=session.id,
                    err=exc,
                )
                token_ledger = TaskTokenLedger(None, root_session_id=session.id)
            ledger_agent_id = None
            ledger_call_kind = None
        if isinstance(getattr(session, "custom_data", None), dict):
            session.custom_data["_token_ledger"] = token_ledger
        runtime = Runtime(
            config=config,
            oauth=oauth,
            llm=llm,
            session=session,
            builtin_args=BuiltinSystemPromptArgs(
                KIMI_WORK_DIR=session.work_dir,
                KIMI_SKILLS="",
                KIMI_OS=environment.os_kind,
                KIMI_SHELL=resolve_platform_shell_name(
                    environment.os_kind, configured_agent_shell_name()
                ),
            ),
            denwa_renji=DenwaRenji(),
            approval=Approval(state=approval_state),
            labor_market=LaborMarket(),
            environment=environment,
            notifications=notifications,
            background_tasks=BackgroundTaskManager(
                session,
                config.background,
                notifications=notifications,
            ),
            skills=skills_by_name,
            additional_dirs=additional_dirs,
            # Only expose skills roots outside the workspace for tool access;
            # project-level roots are already within work_dir.
            skills_dirs=[
                r for r in skills_roots_canonical if not is_within_directory(r, session.work_dir)
            ],
            skill_roots_loader=load_skill_roots,
            subagent_store=SubagentStore(session),
            approval_runtime=ApprovalRuntime(),
            root_wire_hub=RootWireHub(),
            role="root",
            skill_usage_store=skill_usage_store,
            constraint_ledger=constraint_ledger,
            artifact_store=artifact_store,
            working_state_store=working_state_store,
            memory_store=memory_store,
            token_ledger=token_ledger,
            token_ledger_agent_id=ledger_agent_id,
            token_ledger_call_kind=ledger_call_kind,
        )
        refresh_runtime_skill_catalog(runtime)
        return runtime

    def copy_for_subagent(
        self,
        *,
        agent_id: str,
        subagent_type: str,
        llm_override: LLM | None = None,
    ) -> Runtime:
        """Clone runtime for a subagent.

        Branch isolation:
        * ``constraint_ledger`` is a read-through copy-on-write
          :class:`ScopedConstraintLedger` — the child inherits the parent's
          active constraints read-only and persists any local constraints in
          its own subagent directory without mutating the parent's live ledger.
        * ``working_state_store`` is a child-scoped
          :class:`WorkingStateStore` under the subagent directory.
        * ``artifact_store`` stays shared at the session level (durable
          artifacts live in ``<session.dir>/artifacts``), and the child can
          persist ``subagent_report`` artifacts there.
        """
        sub_dir: Path | None = None
        try:
            if self.subagent_store is not None:
                sub_dir = self.subagent_store.instance_dir(agent_id)
            else:
                sub_dir = self.session.dir / "subagents" / agent_id
        except Exception:
            sub_dir = None

        scoped_ledger: Any = self.constraint_ledger
        try:
            from kimi_cli.soul.constraint_ledger import (
                ConstraintLedger,
                ScopedConstraintLedger,
            )

            if isinstance(self.constraint_ledger, ConstraintLedger):
                enabled = bool(
                    getattr(
                        getattr(self.config, "loop_control", None),
                        "constraint_ledger_enabled",
                        True,
                    )
                )
                if sub_dir is not None:
                    scoped_ledger = ScopedConstraintLedger.for_subagent(
                        self.constraint_ledger,
                        sub_dir,
                        enabled=enabled,
                    )
                else:
                    scoped_ledger = ScopedConstraintLedger.for_subagent(
                        self.constraint_ledger, self.session.dir / "subagents" / agent_id,
                        enabled=enabled,
                    )
        except Exception as exc:  # noqa: BLE001 — isolation setup must never break dispatch
            logger.warning(
                "Failed to build scoped constraint ledger for subagent {aid}: {err}",
                aid=agent_id,
                err=exc,
            )
            scoped_ledger = self.constraint_ledger

        scoped_working_state: Any = None
        try:
            from kimi_cli.soul.working_state import WorkingStateStore

            if sub_dir is None:
                sub_dir = self.session.dir / "subagents" / agent_id
            workspace = getattr(self.session, "work_dir", None)
            scoped_working_state = WorkingStateStore(
                path=sub_dir / "working_state.json",
                work_dir=str(workspace) if workspace is not None else None,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to build scoped working state for subagent {aid}: {err}",
                aid=agent_id,
                err=exc,
            )
            scoped_working_state = self.working_state_store

        artifact_store = self.artifact_store
        if artifact_store is None:
            try:
                from kimi_cli.soul.artifact_store import get_artifact_store

                lc = getattr(self.config, "loop_control", None)
                artifact_store = get_artifact_store(
                    self.session,
                    retention_days=getattr(lc, "artifact_retention_days", 14),
                    max_session_bytes=getattr(
                        lc, "artifact_max_session_bytes", 100 * 1024 * 1024
                    ),
                )
            except Exception:  # noqa: BLE001
                artifact_store = None

        return Runtime(
            config=self.config,
            oauth=self.oauth,
            llm=llm_override if llm_override is not None else self.llm,
            session=self.session,
            builtin_args=self.builtin_args,
            denwa_renji=DenwaRenji(),  # subagent must have its own DenwaRenji
            approval=self.approval.share(),
            labor_market=self.labor_market,
            environment=self.environment,
            notifications=self.notifications,
            background_tasks=self.background_tasks.copy_for_role("subagent"),
            skills=self.skills,
            # Share the same list reference so /add-dir mutations propagate to all agents
            additional_dirs=self.additional_dirs,
            skills_dirs=self.skills_dirs,
            skill_roots_loader=self.skill_roots_loader,
            subagent_store=self.subagent_store,
            approval_runtime=self.approval_runtime,
            root_wire_hub=self.root_wire_hub,
            subagent_id=agent_id,
            subagent_type=subagent_type,
            # One gate per conversation tree: a subagent's background
            # compaction must never take the provider slot from the root turn.
            llm_request_gate=self.llm_request_gate,
            token_ledger=self.token_ledger,
            token_ledger_agent_id=agent_id,
            token_ledger_call_kind="subagent",
            role="subagent",
            read_only=self.read_only,
            hook_engine=self.hook_engine,
            ui_mode=self.ui_mode,
            resumed=self.resumed,
            skill_usage_store=self.skill_usage_store,
            constraint_ledger=scoped_ledger,
            artifact_store=artifact_store,
            working_state_store=scoped_working_state,
            memory_store=self.memory_store,
        )


@dataclass(frozen=False, slots=True, kw_only=True)
class Agent:
    """The loaded agent."""

    name: str
    system_prompt: str | Callable[[Runtime, bool], str]
    system_prompt_cached: str | None = None
    toolset: Toolset
    runtime: Runtime
    """Each agent has its own runtime, which should be derived from its main agent."""

    def get_system_prompt(self, is_compacting: bool = False, compact_export_path: str | None = None) -> str:
        if callable(self.system_prompt):
            if is_compacting:
                # cache-05: the compacting render is one-shot and NEVER
                # overwrites the normal persistent cache slot. compact_context
                # explicitly promotes it to ``system_prompt_cached`` only after
                # a successful export.
                return self._render_system_prompt(
                    is_compacting=True, compact_export_path=compact_export_path
                )
            if self.system_prompt_cached is None:
                self.system_prompt_cached = self._render_system_prompt(
                    is_compacting=False, compact_export_path=None
                )
            return self.system_prompt_cached
        return self.system_prompt

    def _render_system_prompt(self, *, is_compacting: bool, compact_export_path: str | None) -> str:
        """Render the system-prompt template with *is_compacting* semantics.

        ``compact_export_path`` is converted to a path relative to the work
        directory (when possible) so the rendered value is stable regardless of
        the machine-specific absolute prefix.
        """
        if compact_export_path is not None:
            try:
                work_dir = self.runtime.builtin_args.KIMI_WORK_DIR
                if work_dir is not None:
                    compact_export_path = str(Path(compact_export_path).relative_to(str(work_dir)))
            except ValueError:
                # If relpath fails (different drives on Windows), keep absolute
                pass
        sig = inspect.signature(self.system_prompt)
        if len(sig.parameters) >= 3:
            return self.system_prompt(self.runtime, is_compacting, compact_export_path)
        return self.system_prompt(self.runtime, is_compacting)


async def load_agent(
    agent_file: Path,
    runtime: Runtime,
    *,
    mcp_configs: list[MCPConfig] | list[dict[str, Any]],
    start_mcp_loading: bool = True,
    # record failed tool-call
    **custom_arguments # Add by maxwell
) -> Agent:
    """
    Load agent from specification file.

    Raises:
        FileNotFoundError: When the agent file is not found.
        AgentSpecError(KimiCLIException, ValueError): When the agent specification is invalid.
        SystemPromptTemplateError(KimiCLIException, ValueError): When the system prompt template
            is invalid.
        InvalidToolError(KimiCLIException, ValueError): When any tool cannot be loaded.
        MCPConfigError(KimiCLIException, ValueError): When any MCP configuration is invalid.
        MCPRuntimeError(KimiCLIException, RuntimeError): When any MCP server cannot be connected.
    """
    logger.info("Loading agent: {agent_file}", agent_file=agent_file)
    agent_spec = load_agent_spec(agent_file)
    # Record the active manifest's shell preference on Runtime BEFORE
    # toolset.load_tools(...) so tool __init__ gates see it (not just the global
    # default agent file), and keep KIMI_SHELL aligned with it.
    runtime.agent_shell_preference = agent_spec.shell
    with contextlib.suppress(Exception):
        runtime.builtin_args = replace(
            runtime.builtin_args,
            KIMI_SHELL=resolve_platform_shell_name(
                runtime.builtin_args.KIMI_OS,
                None,
                runtime=runtime,
                agent_spec=agent_spec,
            ),
        )
    custom_system_prompt = custom_arguments.get('custom_system_prompt')
    if custom_system_prompt is not None:
        system_prompt: str | Callable[[Runtime, bool], str] = custom_system_prompt
    else:
        system_prompt = _load_system_prompt(
            agent_spec.system_prompt_path,
            agent_spec.system_prompt_args,
            runtime.builtin_args,
        )

    # Register built-in subagent types before loading tools because some tools render
    # descriptions from the labor market on initialization.
    for subagent_name, subagent_spec in agent_spec.subagents.items():
        logger.debug(
            "Registering builtin subagent type: {subagent_name}", subagent_name=subagent_name
        )
        builtin_spec = load_agent_spec(subagent_spec.path)
        tool_policy = (
            ToolPolicy(mode="allowlist", tools=tuple(builtin_spec.allowed_tools))
            if builtin_spec.allowed_tools is not None
            else ToolPolicy(mode="inherit")
        )
        runtime.labor_market.add_builtin_type(
            AgentTypeDefinition(
                name=subagent_name,
                description=subagent_spec.description,
                agent_file=subagent_spec.path,
                when_to_use=builtin_spec.when_to_use,
                default_model=builtin_spec.model,
                tool_policy=tool_policy,
            )
        )

    toolset = KimiToolset(runtime=runtime)
    tool_deps = {
        KimiToolset: toolset,
        Runtime: runtime,
        # TODO: remove all the following dependencies and use Runtime instead
        Config: runtime.config,
        BuiltinSystemPromptArgs: runtime.builtin_args,
        Session: runtime.session,
        DenwaRenji: runtime.denwa_renji,
        Approval: runtime.approval,
        LaborMarket: runtime.labor_market,
        Environment: runtime.environment,
    }
    custom_data = custom_arguments.get('custom_data')
    if custom_data is not None:
        runtime.session.custom_data.update(custom_data)

    vfs_path: Path | None = custom_arguments.get('vfs_path')
    if vfs_path is not None:
        vfs = VFS(
            virtual_root=vfs_path,
            work_dir=Path(str(runtime.builtin_args.KIMI_WORK_DIR))
        )
        tool_deps[VFS] = vfs
    else:
        tool_deps[VFS] = None
    tools = agent_spec.allowed_tools if agent_spec.allowed_tools is not None else agent_spec.tools
    excluded_tools = [*agent_spec.exclude_tools, *agent_spec.disabled_tools]
    if excluded_tools:
        logger.debug("Excluding tools: {tools}", tools=excluded_tools)
        tools = _filter_excluded_tools(tools, excluded_tools)
    toolset.load_tools(tools, tool_deps)

    # Manifest-level second-class demotions (e.g. subagent/todo_list for worker)
    if agent_spec.second_class_tools:
        toolset.mark_second_class(agent_spec.second_class_tools)

    # Windows single-primary-shell policy: when both shells loaded, PowerShell
    # is demoted to second class (discoverable via tool_search) unless the
    # manifest prefers pwsh or the operator opted into both shells.
    if sys.platform == "win32":
        _apply_windows_shell_policy(toolset, agent_spec, runtime)

    # Load plugin tools
    from kimi_cli.plugin.manager import get_plugins_dir
    from kimi_cli.plugin.tool import load_plugin_tools

    plugin_tools = load_plugin_tools(get_plugins_dir(), runtime.config, approval=runtime.approval)
    for plugin_tool in plugin_tools:
        if toolset.find(plugin_tool.name) is not None:
            logger.warning(
                "Plugin tool '{name}' conflicts with an existing tool, skipping",
                name=plugin_tool.name,
            )
            continue
        toolset.add(plugin_tool, source="plugin")

    # Expose the populated toolset before any lazy system_prompt_func(runtime, ...)
    # render (invoked later via Agent.get_system_prompt()).
    runtime._kx_toolset = toolset

    if mcp_configs:
        validated_mcp_configs: list[MCPConfig] = []
        if mcp_configs:
            from fastmcp.mcp_config import MCPConfig

            for mcp_config in mcp_configs:
                try:
                    validated_mcp_configs.append(
                        mcp_config
                        if isinstance(mcp_config, MCPConfig)
                        else MCPConfig.model_validate(mcp_config)
                    )
                except pydantic.ValidationError as e:
                    raise MCPConfigError(f"Invalid MCP config: {e}") from e
        if start_mcp_loading:
            await toolset.load_mcp_tools(validated_mcp_configs, runtime, in_background=True)
        else:
            toolset.defer_mcp_tool_loading(validated_mcp_configs, runtime)

    # Keep the startup skill catalog honest about whether `skill` is directly
    # callable or withheld behind tool_search: a deferred `skill` cannot be
    # called, so point the model at each SKILL.md path via first-class `read`.
    skill_tool = toolset.find("skill")
    skill_tool_deferred = (
        skill_tool is None
        or toolset.is_second_class("skill")
        or toolset.is_deferred("skill")
        or not bool(getattr(skill_tool, "is_first_class", True))
    )
    runtime.skill_tool_deferred = skill_tool_deferred
    refresh_runtime_skill_catalog(runtime, skill_tool_deferred=skill_tool_deferred)
    if custom_system_prompt is None:
        system_prompt = _load_system_prompt(
            agent_spec.system_prompt_path,
            agent_spec.system_prompt_args,
            runtime.builtin_args,
        )

    return Agent(
        name=agent_spec.name,
        system_prompt=system_prompt,
        toolset=toolset,
        runtime=runtime
    )


def _apply_windows_shell_policy(toolset: KimiToolset, agent_spec: Any, runtime: Runtime) -> None:
    """Enforce Windows shell preference alignment (pwsh default, bash on opt-in).

    Uses ``resolve_effective_shell_preference`` (``loop_control.default_shell``
    > ``agent_spec.shell`` > global default manifest) so Bash's ``SkipThisTool``
    gate and the first-class/second-class demotion never disagree.
    """
    names = {name for name in ("bash", "pwsh") if toolset.find(name) is not None}
    if not names:
        return
    if "bash" not in names:
        # pwsh is the only loaded shell: ensure it is first-class even if a
        # manifest listed it under second_class_tools.
        toolset.mark_first_class(["pwsh"])
        return

    enable_both = False
    try:
        session = getattr(runtime, "session", None)
        custom_config = getattr(session, "custom_config", None)
        if isinstance(custom_config, dict):
            config_json = custom_config.get("config_json")
            if isinstance(config_json, dict):
                shell_cfg = config_json.get("shell")
                if isinstance(shell_cfg, dict):
                    enable_both = bool(
                        shell_cfg.get("enable_both_shells", False)
                        or shell_cfg.get("allow_both_shells", False)
                    )
    except Exception:
        enable_both = False
    if enable_both:
        toolset.mark_first_class(list(names))
        return

    if "pwsh" not in names:
        toolset.mark_first_class(["bash"])
        return

    preferred = resolve_effective_shell_preference(runtime, agent_spec)
    if preferred == "bash":
        toolset.mark_second_class(["pwsh"])
        toolset.mark_first_class(["bash"])
    else:
        # "powershell" or None: pwsh is the Windows default first-class shell.
        toolset.mark_second_class(["bash"])
        toolset.mark_first_class(["pwsh"])


def _resolve_tool_entry_class(entry: str) -> type | None:
    """Best-effort resolution of a manifest ``module:attr`` entry to its tool class."""
    module_name, sep, attr = entry.rpartition(":")
    if not sep:
        return None
    try:
        import importlib

        from kimi_cli.tools import resolve_tool_class

        module = importlib.import_module(module_name)
        return resolve_tool_class(module, attr)
    except Exception:  # noqa: BLE001 — an unresolvable exclusion is a no-op
        return None


def _filter_excluded_tools(tools: list[str], excluded: list[str]) -> list[str]:
    """Drop manifest entries matched by ``exclude_tools`` / ``disabled_tools``.

    Matches both exact manifest strings and resolved tool classes, so a tool
    listed by class name (``kimi_cli.tools.todo:TodoList``) is still excluded
    from the same tool listed by tool name (``kimi_cli.tools.todo:todo_list``)
    and vice versa.
    """
    excluded_entries = set(excluded)
    excluded_classes = {
        cls
        for entry in excluded
        if (cls := _resolve_tool_entry_class(entry)) is not None
    }
    bare_excluded = {
        entry.strip().lower()
        for entry in excluded
        if isinstance(entry, str) and entry.strip() and ":" not in entry
    }
    kept: list[str] = []
    for tool in tools:
        if tool in excluded_entries or tool.strip().lower() in bare_excluded:
            continue
        cls = _resolve_tool_entry_class(tool)
        if cls is not None:
            if cls in excluded_classes:
                continue
            if bare_excluded:
                cls_names = {
                    str(getattr(cls, "name", "") or "").strip().lower(),
                    cls.__name__.strip().lower(),
                }
                if cls_names & bare_excluded:
                    continue
        kept.append(tool)
    return kept


def _render_spec_arg_template(
    value: str,
    env: JinjaEnvironment,
    builtin_context: dict[str, Any],
    path: Path,
    key: str,
) -> str:
    """Render template expressions (``${KIMI_SHELL}`` ...) inside a spec arg.

    Jinja renders ``${ROLE_ADDITIONAL}`` verbatim, so template syntax inside
    string values such as explore.yaml's ``ROLE_ADDITIONAL`` would otherwise
    stay literal.  Render those values once against the builtin args first so
    they become platform-aware too.
    """
    if "${" not in value and "{%" not in value:
        return value
    try:
        return env.from_string(value).render(builtin_context)
    except UndefinedError as exc:
        raise SystemPromptTemplateError(
            f"Missing system prompt arg in {path} ({key}): {exc}"
        ) from exc
    except TemplateError as exc:
        raise SystemPromptTemplateError(
            f"Invalid system prompt template: {path} ({key}): {exc}"
        ) from exc


def _load_system_prompt(
    path: Path, args: dict[str, str], builtin_args: BuiltinSystemPromptArgs
) -> str:
    logger.info("Loading system prompt: {path}", path=path)
    system_prompt = path.read_text(encoding="utf-8").strip()
    logger.debug(
        "Substituting system prompt with builtin args: {builtin_args}, spec args: {spec_args}",
        builtin_args=builtin_args,
        spec_args=args,
    )
    env = JinjaEnvironment(
        loader=FileSystemLoader(path.parent),
        keep_trailing_newline=True,
        lstrip_blocks=True,
        trim_blocks=True,
        variable_start_string="${",
        variable_end_string="}",
        undefined=StrictUndefined,
    )
    builtin_context = asdict(builtin_args)
    rendered_args = {
        key: (
            _render_spec_arg_template(value, env, builtin_context, path, key)
            if isinstance(value, str)
            else value
        )
        for key, value in args.items()
    }
    try:
        template = env.from_string(system_prompt)
        return template.render(builtin_context, **rendered_args)
    except UndefinedError as exc:
        raise SystemPromptTemplateError(f"Missing system prompt arg in {path}: {exc}") from exc
    except TemplateError as exc:
        raise SystemPromptTemplateError(f"Invalid system prompt template: {path}: {exc}") from exc
