from __future__ import annotations

import inspect
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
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
from kimi_cli.utils.environment import Environment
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
    Consumed by the todo tool (ALL_DONE_REMINDER) and kimix.utils.prompting's
    _maybe_build_todo_reminder to inject the original request into reminders.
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
    """Live working-state constraint ledger shared with dispatched subagents."""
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
    soul: Any = None
    """The ``KimiSoul`` owning this runtime, set when the soul is constructed.

    Tools that answer a question from the parent/main agent while that agent
    is suspended in a tool call (the subagent ``ask`` bridge) need the owning
    soul's context and provider; the runtime carries them without importing
    ``KimiSoul`` (which imports this module).
    """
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
        max_ctx_for_skills = llm.max_context_size if llm is not None else None
        skill_budget = (
            min(int(max_ctx_for_skills * lc.skill_catalog_max_ratio), lc.skill_catalog_max_tokens)
            if max_ctx_for_skills
            else lc.skill_catalog_max_tokens
        )
        try:
            skills_formatted = format_skills_for_prompt(
                skills,
                max_context_size=max_ctx_for_skills,
                max_budget_tokens=max(128, skill_budget),
                max_description_chars=lc.skill_description_max_chars,
                usage_scores=skill_usage_store.scores(),
            )
        except TypeError:
            # Backward-compatible fallback for tests monkeypatching
            # ``format_skills_for_prompt`` with a 1-argument stub.
            skills_formatted = format_skills_for_prompt(skills)
        constraint_ledger = ConstraintLedger.for_session(
            session.dir,
            enabled=lc.constraint_ledger_enabled,
        )
        try:
            setattr(session, "constraint_ledger", constraint_ledger)
        except Exception:  # noqa: BLE001 — non-critical attribute attachment
            pass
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
        return Runtime(
            config=config,
            oauth=oauth,
            llm=llm,
            session=session,
            builtin_args=BuiltinSystemPromptArgs(
                KIMI_WORK_DIR=session.work_dir,
                KIMI_SKILLS=skills_formatted or '',
                KIMI_OS=environment.os_kind,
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
            # Only expose skills roots outside the workspace for Glob access;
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
        )

    def copy_for_subagent(
        self,
        *,
        agent_id: str,
        subagent_type: str,
        llm_override: LLM | None = None,
    ) -> Runtime:
        """Clone runtime for a subagent."""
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
            role="subagent",
            read_only=self.read_only,
            hook_engine=self.hook_engine,
            ui_mode=self.ui_mode,
            resumed=self.resumed,
            skill_usage_store=self.skill_usage_store,
            constraint_ledger=self.constraint_ledger,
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

    toolset = KimiToolset() # Add by maxwell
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
    if agent_spec.exclude_tools:
        logger.debug("Excluding tools: {tools}", tools=agent_spec.exclude_tools)
        tools = [tool for tool in tools if tool not in agent_spec.exclude_tools]
    toolset.load_tools(tools, tool_deps)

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

    return Agent(
        name=agent_spec.name,
        system_prompt=system_prompt,
        toolset=toolset,
        runtime=runtime
    )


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
    try:
        template = env.from_string(system_prompt)
        return template.render(asdict(builtin_args), **args)
    except UndefinedError as exc:
        raise SystemPromptTemplateError(f"Missing system prompt arg in {path}: {exc}") from exc
    except TemplateError as exc:
        raise SystemPromptTemplateError(f"Invalid system prompt template: {path}: {exc}") from exc
