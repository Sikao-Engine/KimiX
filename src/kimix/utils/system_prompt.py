from typing import Optional, Callable, Any
from pathlib import Path
import os
import orjson
from enum import Enum
from kaos.path import KaosPath
import kimix.base as base
from kimi_cli.soul.agent import BuiltinSystemPromptArgs
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.reason import ToolCallReason
from kimi_cli.utils.tokens import count_tokens
from kimix.utils.tool_guidance import build_tool_guidance, resolve_first_class_shell_and_schemas

# Prompt string templates. Multi-line item lists use one bullet per line.
_TEMPLATES: dict[str, str] = {
    'sp_template': '{TOOL_CONVENTIONS}{AGENT_ROLE}:\n{NUMBERED}\n{AGENTS_MD}{SKILLS}',
    'sp_tool_conventions': '''\
# Tools
- Long outputs fold (first/last N lines kept), deduped and token-filtered.
- `wait_for_pattern` blocks up to `timeout` seconds.
- `cwd`/`workdir` sets the working directory.
''',
    'sp_base_items': 'OS: {KIMI_OS} WORK DIR: {KIMI_WORK_DIR}\n',
    'sp_windows_item': 'Windows paths use `\\`, never `/`.\n',
    'sp_worker_tools': 'Deferred tools are available via `tool_search(exact_name=...)`.\n',
    'sp_worker_core': '''\
Parallel tool calls.
Read files/skills first; act on evidence.
Persist until done; finish the turn only when the task is complete.
Use `{shell_name}`/`python` for long commands; on error retry, adjust, or decompose.
Verify with tests/checks — never declare done from reading alone; run the acceptance examples the prompt states, not only repo tests.
Never claim a test/command passed unless you ran it in this session and observed exit 0; never claim an edit is in place without evidence (re-read or diff).
Bug fixes: turn each requirement sentence into a check, reproduce the failure first (red), fix, rerun the same check + the visible suite; never weaken or rewrite a test expectation to match the implementation.
Edit files with `edit`/`write`, never a silent string replace in {shell_name}; scripted edits ({shell_script} replace) must assert the old text existed and replacements > 0, then re-read the changed lines.
Make minimal, idiomatic fixes using standard semantics; never subclass built-ins or override __eq__ to mask edge-case ambiguity.
Avoid re-reading unchanged files or re-running full test suites when targeted checks suffice.
Grep the symbol or test name first, then read a narrow span — not shell cat/find.
Maven: `mvn -o -q` offline, targeted `-Dtest=`; on Windows use {mvn_cmd} (the POSIX `mvn` script fails with a classworlds ClassNotFoundException).
Stateful classes: consume or reset state per call (buffers/stacks consumed or cleared at entry and exit) so repeated and cross-method calls are clean; self-test repeated calls on one instance.
Once a targeted test passes after your last edit, stop — do not re-run it or the full suite.
Final answer: what changed + how it was verified; cite only commands/tests actually run in this session with their observed exit codes (say unverified if not run); no code or output dumps.
''',
    'sp_worker_optional': '{YOLO}\n{SUBAGENT}\n{TRIVIAL}\n',
    'sp_worker_process': 'PID {PID}: NEVER stop your own process.\n',
    'sp_thinker_items': '''\
Think in <thinking>...</thinking>; end with <quit/>. No text outside tags.
Self-verify: catch errors and bad assumptions.
''',
    'sp_todomaker_items': '''\
Plan only; never implement, write files, or run commands — reject such requirements.
Record the plan via `write_plan`/`edit_plan`, with file paths per phase.
''',
    'sp_reader_items': '''\
Research quickly with read/search tools only: read, read_image, grep, code_intel, fetch_url, web_search, skill.
This session is read-only: directly refuse command execution, file changes, or implementation tasks.
`write`/`edit` are report-only: a plain relative path saves under `.kimix_cache/`; absolute paths and other folders are refused.
Report evidence-based findings with file paths or URLs; summarize large sources and note omissions.
''',
    'sp_browser_use_items': '''\
`browser_use` is second-class: call `tool_search(exact_name="browser_use")` once, then call it directly.
Refuse other requests (commands, files, code, plans, todos) without attempting them.
snapshot first for element refs; mutations invalidate them — re-snapshot or use a selector.
Evidence only: quote page title, URL, and visible text; never invent content.
On failure (launch/session, policy, approval, retryable: false), report the error_code and give up — no retries or workarounds.
The caller sees only your final message: make it self-contained and name every skipped step so partial work reads as partial.
''',
    'sp_supervisor_items': '''\
Delegate, don't implement: state goals, constraints, acceptance criteria.
Decompose into non-overlapping tasks; serialize those sharing one output.
Dispatch via `subagent` (background; resume with session_id; stop via `interrupt_agent`).
Route failures via inquiry, then narrow correction.
Verify each result, then once overall.
Final report: tasks, deliverables, verification, unresolved work.
''',
    'sp_student_items': '''\
Work in an independent implementation session and context; the supervisor owns the main conversation.
Implement the plan in the workspace end to end — do not stop at advice; the supervisor reviews and finishes afterwards.
Read every plan document in the supervisor-named plan directory before editing.
Delegate independent, well-scoped subtasks via `subagent` (you still own and verify the result).
Reconcile the plan with the repo and the original request; inspect the code first, resolve minor factual mismatches within scope, and avoid unrelated edits.
Before ending, audit the result and hand the supervisor a factual report: (1) completed work and deviations; (2) every changed file and what changed; (3) verification commands and outcomes; (4) anything unverified, failing, blocked, assumed, or incomplete.
Never claim success from inspection alone. You are a weaker model than the supervisor: when uncertain about requirements or decisions, call `ask` with a self-contained question; do not guess.
''',
    'sp_swarm_leader_items': '''\
`workflow` is second-class: call `tool_search(exact_name="workflow")` once, then call it directly.
Split into independent homogeneous sub-tasks.
Call `workflow` with description, subagent_type (coder/explore/plan), prompt_template with {{item}}, items list.
Dispatch and summarize only. If not parallelizable, explain why and stop.
''',
    'sp_agent_md': '{name}:\n```\n{content}\n```\n',
    'sp_read_agents_md': 'Read {names} before work.\n',
    'sp_skills': 'Skills:\n{skills}\n',
    'sp_weaker_provider_items': '''\
Your model is weaker than the parent agent's: if the task is clearly too difficult, give up early and report what is missing; never fake completion.
Trust the prompt and the files provided over your own knowledge; close with the unverified points and defects, and tell the parent agent to review all your work strictly and carefully.
''',
}

# Optional worker clauses, substituted into ``sp_worker_optional`` per role.
_WORKER_OPTIONAL_CLAUSES: dict[str, str] = {
    'YOLO': 'Yolo: never ask — pick the best option and continue.',
    'SUBAGENT': (
        'Sub-Agent: deliver a self-contained final result — the parent sees only '
        'your result, not your transcript.\n'
    ),
    'TRIVIAL': 'Need clarification? Call `ask` with a self-contained question when available; otherwise output the question and stop — the parent answers by resuming your session.',
}

# Optional anti-repetition rule for every role (kept outside
# ``_TEMPLATES`` so the template character budget does not grow).
_NO_REPEAT_CLAUSE = "Don't repeat yourself."

# Added to delegating parent roles when sub-agents run on a weaker provider
# (kept outside ``_TEMPLATES`` so the template character budget does not grow).
_WEAKER_SUBAGENT_REVIEW_CLAUSE = (
    "Sub-agents run on a weaker model: strictly and carefully review all "
    "their work before accepting it — inspect changed files/diffs, verify "
    "claims against evidence, and re-run checks yourself."
)


def _weaker_sub_agent_configured(session: Any) -> bool:
    """True when delegated sub-agents run on a different (weaker) LLM.

    Mirrors ``kimi_cli.tools.subagent._weaker_provider`` and never raises.
    """
    try:
        from kimix.utils.config import sub_provider_differs

        custom_config = getattr(session, "custom_config", None)
        main_provider = None
        if isinstance(custom_config, dict):
            if custom_config.get("chat_provider") is not None:
                return False
            main_provider = custom_config.get("provider_dict")
        return sub_provider_differs("sub_agent", main_provider)
    except Exception:
        return False


def _load(name: str) -> str:
    """Return an embedded prompt template by name."""
    return _TEMPLATES[name]


def _load_items(name: str, **substitutions: str) -> list[str]:
    """Return the one-item-per-line prompt bullets of an embedded template."""
    text = _load(name)
    for key, value in substitutions.items():
        text = text.replace('{' + key + '}', value)
    return [line for line in text.splitlines() if line.strip()]


# Project instruction files appended to the system prompt, in order. Both are
# agent-instruction conventions (AGENTS.md is the Kimi/Codex one, CLAUDE.md the
# Claude Code one), so a repo may carry either or both.
_AGENT_MD_FILES: tuple[str, ...] = ('AGENTS.md', 'CLAUDE.md')

# A single instruction file larger than this (in UTF-8 bytes) is replaced by a
# short "read it before work" pointer instead of being inlined. Kept small on
# purpose: an inlined file is re-sent on every request, while the pointer costs
# ~6 tokens and one cheap `read` call on the rare turns that need the details.
_AGENT_MD_MAX_BYTES = 1536

# Concise system prompt to reduce LLM overthinking and hallucination
_SYSTEM_PROMP = _load('sp_template').rstrip('\n')
_TOOL_CONVENTIONS = _load('sp_tool_conventions').strip() + '\n'


class SystemPromptType(Enum):
    Worker = 0
    TodoMaker = 1
    Thinker = 2
    TrivialSubAgent = 3
    Supervisor = 4
    Reader = 5
    # Deprecated: the special /swarm command was removed. The `workflow` tool
    # is now an ordinary second-class tool available to any non-subagent
    # session; keep the enum value only to preserve numbering (BrowserUse=7,
    # Student=8) for existing callers and tests.
    SwarmLeader = 6
    BrowserUse = 7
    #: The supervisor workflow's implementation session (see
    #: ``kimix.utils.supervisor``): a *supervised Student*, not a sub-agent.
    Student = 8


# Prompt types whose toolset is fixed by a dedicated agent manifest, relative to
# ``kimix.base._default_agent_file_dir``. A type listed here gets that manifest
# from ``create_session(agent_type=...)`` when the caller passes no ``agent_file``,
# so the prompt and the tools it describes cannot drift apart.
AGENT_TYPE_MANIFESTS: dict[SystemPromptType, str] = {
    SystemPromptType.BrowserUse: 'agent_browser_use.json',
    SystemPromptType.Student: 'agent_worker.json',
}


class SystemPromptCallback:
    # called in role
    role_callback: Callable[[SystemPromptType, list[str]], None] | None = None
    # Replaces the fully assembled prompt (role line, bullets, AGENTS.md, skills)
    # instead of extending it. Signature: ``(agent_type, prompt) -> prompt``.
    # Used by sessions whose whole system prompt is one external document, e.g.
    # a corpus driver feeding a single .md file to a tool-less context.
    prompt_override: Callable[[SystemPromptType, str], str] | None = None


def get_system_prompt(
        yolo: bool | None = None,
        work_dir: Optional[KaosPath] = None,
        extra_system_prompt: SystemPromptCallback | None = None,
        agent_role: SystemPromptType = SystemPromptType.Worker,
        max_system_prompt_tokens: int = 4_000,
        weaker_provider: bool = False,
        weaker_sub_agent: bool | None = None,
) -> Callable[[BuiltinSystemPromptArgs], str]:
    """Build the system-prompt factory for a session.

    ``weaker_provider`` marks a child session whose provider is configured
    differently from its parent's (see ``kimix.utils.config.sub_provider_differs``):
    the delegated-role prompts then tell the model that the task may be beyond
    it, that giving up beats guessing, and that the parent must strictly and
    carefully review all its work.

    ``weaker_sub_agent`` marks a delegating parent session whose sub-agents run
    on a different (weaker) provider; when ``None``, it is resolved from
    ``runtime.session`` and ``kimix.utils.config.sub_provider_differs``.
    """
    work_dir_path = Path(str(work_dir)) if work_dir is not None else Path(
        os.curdir)
    # Resolved lazily inside the prompt function: the files may be created after
    # this factory ran, and a missing file simply contributes nothing.
    agent_md_paths: tuple[tuple[str, Path], ...] = tuple(
        (name, work_dir_path / name) for name in _AGENT_MD_FILES
    )
    yolo = yolo if yolo is not None else base._default_yolo
    # Resolved once per prompt factory on first render and never mutated
    # mid-session (even if tool_search later activates deferred tools).
    _cached_guidance: list[tuple[str, str]] = []

    def system_prompt_func(runtime: Runtime, is_compacting: bool = False, compact_export_path: str | None = None) -> str:
        args = runtime.builtin_args
        tool_conventions = ''
        items: list[str] = []
        env_items: list[str] = []
        agent_md_doc = ''
        skill_doc = ''
        use_agent_md = False
        use_skills = False
        # This prompt is cached across regular and /goal turns. All turn-specific
        # verification and recovery decisions belong in the agent loop.
        control = getattr(getattr(runtime, "config", None), "loop_control", None)
        # Default ON: concise workflow guidance is plain prompt text (no gate,
        # no forced continuation). Explicit False keeps the ablation path.
        guidance = getattr(control, "worker_guidance_enabled", True) is True
        # Independent flag controlling the dynamic '# Tool guidance' block
        # (Worker role only; never injected into other roles).
        tool_guidance_enabled = getattr(control, "tool_guidance_enabled", True) is True
        if not _cached_guidance:
            schemas, resolved_shell, shell_tool_obj, has_deferred = (
                resolve_first_class_shell_and_schemas(runtime)
            )
            resolved_shell_name = resolved_shell if resolved_shell in ('bash', 'pwsh') else 'bash'
            guidance_block = (
                build_tool_guidance(
                    first_class_schemas=schemas,
                    shell_name=resolved_shell_name,
                    shell_tool_obj=shell_tool_obj,
                    has_deferred_tools=has_deferred,
                )
                if tool_guidance_enabled and agent_role is SystemPromptType.Worker
                else ''
            )
            _cached_guidance.append((guidance_block, resolved_shell_name))
        tool_guidance_block, shell_name = _cached_guidance[0]
        env_items.extend(_load_items('sp_base_items', KIMI_OS=args.KIMI_OS,
                         KIMI_WORK_DIR=str(args.KIMI_WORK_DIR)))
        if args.KIMI_OS == 'Windows':
            items.extend(_load_items('sp_windows_item'))
        # Workspace without .git metadata: `git` always fails (exit 128).
        try:
            if guidance and not (work_dir_path / '.git').exists():
                items.append('No `.git` here: skip `git` commands.')
        except OSError:
            pass

        def worker_logic(role: str, is_sub_agent: bool = False, *, supervised: bool = False):
            nonlocal tool_conventions
            if tool_guidance_block:
                tool_conventions = _TOOL_CONVENTIONS.rstrip('\n') + '\n\n' + tool_guidance_block + '\n\n'
            else:
                tool_conventions = _TOOL_CONVENTIONS
            nonlocal role_doc, use_agent_md, use_skills
            use_agent_md = True
            use_skills = True
            role_doc = role
            env_items.extend(_load_items('sp_worker_process', PID=str(os.getpid())))
            if not tool_guidance_block:
                items.extend(_load_items('sp_worker_tools'))
            if guidance:
                mvn_cmd = '`cmd //c mvn.cmd ...`' if shell_name == 'bash' else '`cmd /c mvn.cmd ...`'
                shell_script = 'bash sed/python' if shell_name == 'bash' else 'PowerShell/python'
                core_items = _load_items(
                    'sp_worker_core',
                    shell_name=shell_name,
                    shell_script=shell_script,
                    mvn_cmd=mvn_cmd,
                )
                if tool_guidance_block:
                    core_items = [it for it in core_items if it != 'Parallel tool calls.']
                items.extend(core_items)
            subs = {'YOLO': '', 'SUBAGENT': '', 'TRIVIAL': ''}
            if is_sub_agent:
                subs['SUBAGENT'] = _WORKER_OPTIONAL_CLAUSES['SUBAGENT']
            elif not supervised:
                # A supervised Student may ask its supervisor, so the YOLO
                # "never ask" clause must never be added on its behalf.
                if yolo and guidance:
                    subs['YOLO'] = _WORKER_OPTIONAL_CLAUSES['YOLO']
            items.extend(_load_items('sp_worker_optional', **subs))
        if extra_system_prompt and extra_system_prompt.role_callback:
            extra_system_prompt.role_callback(agent_role, items)

        def weaker_provider_items() -> None:
            """Warn a delegated child whose provider is weaker than its parent's."""
            if weaker_provider:
                items.extend(_load_items('sp_weaker_provider_items'))

        def weaker_sub_agent_review_item() -> None:
            """Warn a delegating parent when its sub-agents run on a weaker model."""
            is_weaker = (
                weaker_sub_agent
                if weaker_sub_agent is not None
                else _weaker_sub_agent_configured(getattr(runtime, "session", None))
            )
            if is_weaker:
                items.append(_WEAKER_SUBAGENT_REVIEW_CLAUSE)

        match agent_role:
            case SystemPromptType.Worker:
                worker_logic("Software engineer assistant")
                weaker_sub_agent_review_item()
            case SystemPromptType.TodoMaker:
                use_agent_md = True
                use_skills = True
                role_doc = "Software engineer planner"
                items.extend(_load_items('sp_todomaker_items'))
            case SystemPromptType.Thinker:
                worker_logic("Software engineer thinker")
                items.extend(_load_items('sp_thinker_items'))
                weaker_sub_agent_review_item()
            case SystemPromptType.TrivialSubAgent:
                worker_logic("Sub-agent of a software engineer assistant", True)
                items.append(_WORKER_OPTIONAL_CLAUSES['TRIVIAL'])
                weaker_provider_items()
            case SystemPromptType.BrowserUse:
                # Single-tool browser worker: the manifest
                # (agent_browser_use.json) fixes the toolset, so neither
                # AGENTS.md nor skills are injected.
                role_doc = "Browser automation agent"
                items.extend(_load_items('sp_browser_use_items'))
            case SystemPromptType.Reader:
                # Read-only research subagent: no AGENTS.md / skills injection —
                # the toolset is fixed by the agent manifest (agent_readonly.json).
                role_doc = "Read-only research subagent"
                items.append(_WORKER_OPTIONAL_CLAUSES['SUBAGENT'])
                items.extend(_load_items('sp_reader_items'))
                weaker_provider_items()
            case SystemPromptType.Supervisor:
                use_agent_md = True
                use_skills = True
                role_doc = "Software engineer supervisor"
                items.extend(_load_items('sp_supervisor_items'))
                weaker_sub_agent_review_item()
            case SystemPromptType.Student:
                # The supervisor workflow's implementation session: a supervised
                # Student, not a sub-agent. It runs on the full worker toolset
                # (agent_worker.json: todo_list, subagent, ...) plus the
                # bridge-gated `ask` tool, must never be told to "never ask" and
                # carries the unconditional weaker-model rule even when provider
                # configuration happens to be identical to the supervisor's.
                worker_logic(
                    "Supervised implementation Student of a software engineer supervisor",
                    supervised=True,
                )
                items.extend(_load_items('sp_student_items'))
                weaker_provider_items()
                weaker_sub_agent_review_item()
            case SystemPromptType.SwarmLeader:
                use_agent_md = True
                use_skills = True
                role_doc = "Swarm orchestrator"
                items.extend(_load_items('sp_swarm_leader_items'))
                weaker_sub_agent_review_item()

        if guidance:
            items.append(_NO_REPEAT_CLAUSE)

        def _existing_agent_md() -> list[tuple[str, Path]]:
            """Return the present instruction files, skipping duplicate targets."""
            found: list[tuple[str, Path]] = []
            seen: set[Path] = set()
            for name, path in agent_md_paths:
                try:
                    if not path.is_file():
                        continue
                    real = path.resolve()
                except OSError:
                    continue
                # CLAUDE.md is often a symlink/copy of AGENTS.md: append the
                # guidance once rather than duplicating it under both names.
                if real in seen:
                    continue
                seen.add(real)
                found.append((name, path))
            return found

        def _read_hint(names: list[str]) -> str:
            if not names:
                return ''
            return _load('sp_read_agents_md').replace('{names}', ', '.join(names))

        def _build_agent_md_doc(files: list[tuple[str, Path]]) -> str:
            if not use_agent_md or not files:
                return ''
            docs: list[str] = []
            oversized: list[str] = []
            for name, path in files:
                try:
                    content = path.read_text(encoding='utf-8', errors='replace')
                except OSError:
                    continue
                if len(content.encode('utf-8')) > _AGENT_MD_MAX_BYTES:
                    oversized.append(name)
                    continue
                docs.append(
                    _load('sp_agent_md')
                    .replace('{name}', name)
                    .replace('{content}', content)
                )
            if oversized:
                docs.append(_read_hint(oversized))
            return ''.join(docs)

        if compact_export_path:
            env_items.append(f"Pre-compaction context exported to: {compact_export_path}")

        if use_skills and args.KIMI_SKILLS:
            skill_doc = _load('sp_skills').replace('{skills}', args.KIMI_SKILLS)
        numbered_block = ''
        if items:
            numbered_block = ''.join(
                f'- {item}\n' for item in items
            )
        agent_md_files = _existing_agent_md() if use_agent_md else []
        agent_md_doc = _build_agent_md_doc(agent_md_files)
        if count_tokens(agent_md_doc) >= max_system_prompt_tokens:
            agent_md_doc = _read_hint([name for name, _ in agent_md_files])
        # Explicit str.replace on the fixed slots only: dynamic blocks (guidance,
        # AGENTS.md content, shell names) are never re-parsed by str.format.
        prompt = (
            _SYSTEM_PROMP
            .replace('{TOOL_CONVENTIONS}', tool_conventions)
            .replace('{AGENT_ROLE}', role_doc.strip())
            .replace('{NUMBERED}', numbered_block)
            .replace('{AGENTS_MD}', agent_md_doc)
            .replace('{SKILLS}', skill_doc)
            .strip()
        )
        if env_items:
            # Trailing volatile <env> footer keeps cross-task prefixes stable.
            env_block = '<env>\n' + ''.join(f'- {item}\n' for item in env_items) + '</env>'
            prompt = f'{prompt}\n\n{env_block}' if prompt else env_block
        if extra_system_prompt and extra_system_prompt.prompt_override:
            overridden = extra_system_prompt.prompt_override(agent_role, prompt)
            if isinstance(overridden, str):
                prompt = overridden.strip()
        return prompt

    return system_prompt_func
