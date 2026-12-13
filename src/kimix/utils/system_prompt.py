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

# Prompt string templates. Multi-line item lists use one bullet per line.
_TEMPLATES: dict[str, str] = {
    'sp_template': '{TOOL_CONVENTIONS}{AGENT_ROLE}:\n{NUMBERED}\n{AGENTS_MD}{SKILLS}',
    'sp_tool_conventions': '''\
# Tools
- Long outputs fold: keep first/last N lines; middle truncated.
- Outputs are deduped and token-filtered.
- Use `rtk <tool> <args>` for known CLI tools (dedupes and truncates).
- `wait_for_pattern` blocks up to `timeout` seconds.
- `cwd`/`workdir` sets the working directory.
''',
    'sp_base_items': 'Parallel tool calls.\nOS: {KIMI_OS} WORK DIR: {KIMI_WORK_DIR}\n',
    'sp_windows_item': 'Windows paths use `\\`, never `/`.\n',
    'sp_worker_core': '''\
Read refs/skills/files first; act on evidence.
Persist until done; one action per turn.
Use `python` for long commands.
On error: retry, adjust, or decompose.
Verify with tests/checks — never declare done from reading alone.
''',
    'sp_worker_optional': '{YOLO}\n{SUBAGENT}\n{TRIVIAL}\n',
    'sp_worker_process': 'PID {PID}: NEVER kill your own process.\n',
    'sp_thinker_items': '''\
Think in <thinking>...</thinking>; end with <quit/>. No text outside tags.
Self-verify: catch errors and bad assumptions.
''',
    'sp_todomaker_items': '''\
Plan only; never implement.
Record the plan via `write_plan`/`edit_plan`, with file paths per phase.
No file writes or commands — reject such requirements.
''',
    'sp_reader_items': '''\
Research quickly with read/search tools only: read, read_image, glob, grep, fetch_url, web_search, skill.
This session is read-only: directly refuse command execution, file changes, or implementation tasks.
Only report files are writable: `write`/`edit` take a plain relative path and save it under `.kimix_cache/`; absolute paths and other folders are refused.
Return concise, evidence-based findings with file paths or URLs; summarize large sources and note omissions.
''',
    'sp_browser_use_items': '''\
Only `browser_use`: this session drives a browser and nothing else.
Directly refuse other requests (commands, file changes, code, plans, todo tracking, research needing another tool); do not attempt them.
snapshot first, then element indices; every mutation invalidates them, so re-snapshot or use a selector for the next action.
Evidence only: quote page title, URL, and visible text; never invent page content.
If `browser_use` itself fails (launch/session error, policy refusal, approval rejection, retryable: false), report the error_code and give up — no retries, no workarounds.
Stop when the objective is done: the caller sees only your final, self-contained message.
Report what you actually did: name every step you did not run (including a call budget you exhausted) and mark the result partial; never claim completion for work you skipped.
''',
    'sp_supervisor_items': '''\
Delegate, don't implement: outline goals, constraints, acceptance criteria.
Decompose into non-overlapping tasks; serial if same output.
Dispatch via `subagent` (background; resume via session_id; stop via `interrupt_agent`).
Route failures via inquiry, then narrow correction.
Track via `todo_list`; verify each result, then one overall verification.
Final report: tasks, deliverables, verification, unresolved work.
''',
    'sp_student_items': '''\
Work in an independent implementation session and context; the supervisor owns the main conversation.
Implement the plan in the workspace end to end; the supervisor reviews and finishes afterwards, so do not stop at advice.
Read every plan document in the plan directory named by the supervisor before editing.
Reconcile the plan with the repo and the original request; inspect the relevant code first.
Resolve minor factual mismatches from the actual code within scope; avoid unrelated edits.
Before ending, audit the result and hand the supervisor a factual report: (1) completed work and intentional plan deviations; (2) every changed file and what changed; (3) verification commands and outcomes; (4) anything unverified, failing, blocked, assumed, or incomplete.
Never claim success from inspection alone; state incomplete items precisely.
You are a weaker model than the supervisor: whenever you are uncertain about a requirement, decision, or assumption, call `ask` with a self-contained question; do not guess.
''',
    'sp_swarm_leader_items': '''\
Split into independent homogeneous sub-tasks.
Call `workflow` with description, subagent_type (coder/explore/plan), prompt_template containing {{item}}, items list.
Dispatch and summarize only. If not parallelizable, explain why and stop.
''',
    'sp_agent_md': '{name}:\n```\n{content}\n```\n',
    'sp_read_agents_md': 'Read {names} before work.\n',
    'sp_skills': 'Skills:\n{skills}\n',
    'sp_weaker_provider_items': '''\
Your model is weaker than the parent agent's: this task may exceed your capability.
If it is clearly too difficult, give up early and report what is missing; never fake completion.
Trust the prompt and the files provided over your own knowledge, which may be incomplete or outdated.
Close with the unverified points and potential defects, and tell the parent agent to review them.
''',
}

# Optional worker clauses, substituted into ``sp_worker_optional`` per role.
_WORKER_OPTIONAL_CLAUSES: dict[str, str] = {
    'YOLO': 'Yolo: never ask — pick the best option and continue.',
    'SUBAGENT': (
        'Sub-Agent: deliver a self-contained final result — the parent sees only '
        'your result, not your transcript.\n'
    ),
    'TRIVIAL': 'Need clarification? Make your final output the question and stop; the parent answers by resuming your session.',
}

# Todo-tracking clause per worker flavor: a regular worker tracks its own
# plan, while a sub-agent must never touch todo operations (the parent owns
# task tracking and the sub-agent toolset has no todo tool).
_WORKER_TODO_CLAUSES: dict[str, str] = {
    'TRACK': 'Track with todo_* tools.',
    'NO_TODO': (
        'Never use `todo_list` or any todo-tracking operations — the parent '
        'agent owns task tracking.'
    ),
    'NO_TODO_SUPERVISED': (
        'Never use `todo_list` or any todo-tracking operations — the supervisor '
        'owns task tracking.'
    ),
}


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
# short "read it before work" pointer instead of being inlined.
_AGENT_MD_MAX_BYTES = 4096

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
) -> Callable[[BuiltinSystemPromptArgs], str]:
    """Build the system-prompt factory for a session.

    ``weaker_provider`` marks a child session whose provider is configured
    differently from its parent's (see ``kimix.utils.config.sub_provider_differs``):
    the delegated-role prompts then tell the model that the task may be beyond
    it, that giving up beats guessing, and that the parent must review its work.
    """
    work_dir_path = Path(str(work_dir)) if work_dir is not None else Path(
        os.curdir)
    # Resolved lazily inside the prompt function: the files may be created after
    # this factory ran, and a missing file simply contributes nothing.
    agent_md_paths: tuple[tuple[str, Path], ...] = tuple(
        (name, work_dir_path / name) for name in _AGENT_MD_FILES
    )
    yolo = yolo if yolo is not None else base._default_yolo

    def system_prompt_func(runtime: Runtime, is_compacting: bool = False, compact_export_path: str | None = None) -> str:
        args = runtime.builtin_args
        tool_conventions = ''
        items: list[str] = []
        agent_md_doc = ''
        skill_doc = ''
        use_agent_md = False
        use_skills = False
        items.extend(_load_items('sp_base_items', KIMI_OS=args.KIMI_OS,
                     KIMI_WORK_DIR=str(args.KIMI_WORK_DIR)))
        if args.KIMI_OS == 'Windows':
            items.extend(_load_items('sp_windows_item'))

        def worker_logic(role: str, is_sub_agent: bool = False, *, supervised: bool = False):
            nonlocal tool_conventions
            tool_conventions = _TOOL_CONVENTIONS
            nonlocal role_doc, use_agent_md, use_skills
            use_agent_md = True
            use_skills = True
            role_doc = role
            items.extend(_load_items('sp_worker_process', PID=str(os.getpid())))
            items.extend(_load_items('sp_worker_core'))
            # Both a sub-agent and a supervised Student leave todo tracking to
            # the parent/supervisor (their manifests have no todo tool).
            if supervised:
                items.append(_WORKER_TODO_CLAUSES['NO_TODO_SUPERVISED'])
            elif is_sub_agent:
                items.append(_WORKER_TODO_CLAUSES['NO_TODO'])
            else:
                items.append(_WORKER_TODO_CLAUSES['TRACK'])
            subs = {'YOLO': '', 'SUBAGENT': '', 'TRIVIAL': ''}
            if is_sub_agent:
                subs['SUBAGENT'] = _WORKER_OPTIONAL_CLAUSES['SUBAGENT']
            elif not supervised:
                # A supervised Student may ask its supervisor, so the YOLO
                # "never ask" clause must never be added on its behalf.
                if yolo:
                    subs['YOLO'] = _WORKER_OPTIONAL_CLAUSES['YOLO']
            items.extend(_load_items('sp_worker_optional', **subs))
        if extra_system_prompt and extra_system_prompt.role_callback:
            extra_system_prompt.role_callback(agent_role, items)

        def weaker_provider_items() -> None:
            """Warn a delegated child whose provider is weaker than its parent's."""
            if weaker_provider:
                items.extend(_load_items('sp_weaker_provider_items'))

        match agent_role:
            case SystemPromptType.Worker:
                worker_logic("Software engineer assistant")
            case SystemPromptType.TodoMaker:
                use_agent_md = True
                use_skills = True
                role_doc = "Software engineer planner"
                items.extend(_load_items('sp_todomaker_items'))
            case SystemPromptType.Thinker:
                worker_logic("Software engineer thinker")
                items.extend(_load_items('sp_thinker_items'))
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
            case SystemPromptType.Student:
                # The supervisor workflow's implementation session: a supervised
                # Student, not a sub-agent. It owns no todo list, must never be
                # told to "never ask" (it has the `ask` tool) and carries the
                # unconditional weaker-model rule even when provider
                # configuration happens to be identical to the supervisor's.
                worker_logic(
                    "Supervised implementation Student of a software engineer supervisor",
                    supervised=True,
                )
                items.extend(_load_items('sp_student_items'))
                weaker_provider_items()
            case SystemPromptType.SwarmLeader:
                use_agent_md = True
                use_skills = True
                role_doc = "Swarm orchestrator"
                items.extend(_load_items('sp_swarm_leader_items'))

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
            items.append(f"Pre-compaction context exported to: {compact_export_path}")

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
        prompt = _SYSTEM_PROMP.format(
            TOOL_CONVENTIONS=tool_conventions,
            AGENT_ROLE=role_doc.strip(),
            NUMBERED=numbered_block,
            AGENTS_MD=agent_md_doc,
            SKILLS=skill_doc,
        ).strip()
        if extra_system_prompt and extra_system_prompt.prompt_override:
            overridden = extra_system_prompt.prompt_override(agent_role, prompt)
            if isinstance(overridden, str):
                prompt = overridden.strip()
        return prompt

    return system_prompt_func
