"""Built-in soul slash commands.

Core session commands (context management, approval modes, workspace dirs,
export/import) implemented as plain functions over a static dispatch table.
``KimiSoul.run`` parses a leading ``/name [args]`` token and dispatches here;
wire/ACP clients discover the available commands via :func:`list_command_infos`.
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import regex as re
from kaos.path import KaosPath
from kosong.message import Message

import kimi_cli.prompts as prompts
from kimi_cli import logger
from kimi_cli.soul import wire_send
from kimi_cli.soul.compaction import ManualCompactionError
from kimi_cli.soul.context import Context
from kimi_cli.soul.message import system
from kimi_cli.utils.export import is_sensitive_file
from kimi_cli.utils.path import load_agents_md, sanitize_cli_path, shorten_home
from kimi_cli.wire.types import StatusUpdate, TextPart

if TYPE_CHECKING:
    from kimi_cli.soul.kimisoul import KimiSoul

type SoulSlashCmdFunc = Callable[[KimiSoul, str], None | Awaitable[None]]
"""
A function that runs as a KimiSoul-level slash command.

Raises:
    Any exception that can be raised by `Soul.run`.
"""

_COMMAND_NAME_RE = re.compile(r"^\/([a-zA-Z0-9_-]+)")


@dataclass(frozen=True, slots=True)
class SlashCommandInfo:
    """Public description of a soul slash command (for wire/ACP clients)."""

    name: str
    description: str
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SlashCommandCall:
    name: str
    args: str
    raw_input: str


def parse_slash_command_call(user_input: str) -> SlashCommandCall | None:
    """
    Parse a slash command call from user input.

    Returns:
        SlashCommandCall if a slash command is found, else None. The `args` field contains
        the raw argument string after the command name.
    """
    user_input = user_input.strip()
    if not user_input or not user_input.startswith("/"):
        return None

    name_match = _COMMAND_NAME_RE.match(user_input)

    if not name_match:
        return None

    command_name = name_match.group(1)
    if len(user_input) > name_match.end() and not user_input[name_match.end()].isspace():
        return None
    raw_args = user_input[name_match.end() :].lstrip()
    return SlashCommandCall(name=command_name, args=raw_args, raw_input=user_input)


async def cmd_init(soul: KimiSoul, args: str):
    """Analyze the codebase and generate an `AGENTS.md` file"""
    from kimi_cli.soul.kimisoul import KimiSoul

    with tempfile.TemporaryDirectory() as temp_dir:
        tmp_context = Context(file_backend=Path(temp_dir) / "context.jsonl")
        # The temporary soul reuses the main agent and therefore its Runtime.
        # Restore the runtime hooks it temporarily overwrites and release its
        # JSONL handles before the temporary directory is removed (Windows
        # cannot delete files that are still open).
        hook_attrs = (
            "soul",
            "history_index",
            "on_recall_ref",
            "on_skills_changed",
            "llm_request_gate",
            "constraint_ledger",
            "memory_store",
        )
        previous_hooks = {
            name: getattr(soul.runtime, name, None) for name in hook_attrs
        }
        had_hooks = {
            name: hasattr(soul.runtime, name) for name in hook_attrs
        }
        previous_prompt_cache = soul.agent.system_prompt_cached
        shared_toolset = getattr(soul.agent, "toolset", None)
        previous_token_provider = getattr(shared_toolset, "_context_token_provider", None)
        tmp_soul: KimiSoul | None = None
        tmp_callback = None
        try:
            tmp_soul = KimiSoul(soul.agent, context=tmp_context)
            tmp_callback = getattr(
                getattr(tmp_soul, "_prefix_freeze", None),
                "record_tool_mutation",
                None,
            )
            await tmp_soul.run(prompts.INIT)
        finally:
            if tmp_soul is not None:
                with contextlib.suppress(Exception):
                    tmp_soul._history_index.close()
            with contextlib.suppress(Exception):
                await tmp_context.close()
            if tmp_callback is not None:
                with contextlib.suppress(Exception):
                    toolset = getattr(soul.agent, "toolset", None)
                    if toolset is not None and hasattr(
                        toolset, "remove_mutation_callback"
                    ):
                        toolset.remove_mutation_callback(tmp_callback)
            temp_memory_store = getattr(soul.runtime, "memory_store", None)
            if (
                temp_memory_store is not None
                and temp_memory_store is not previous_hooks.get("memory_store")
            ):
                with contextlib.suppress(Exception):
                    temp_memory_store.close()
            for name, value in previous_hooks.items():
                with contextlib.suppress(Exception):
                    if had_hooks[name]:
                        setattr(soul.runtime, name, value)
                    else:
                        delattr(soul.runtime, name)
            with contextlib.suppress(Exception):
                soul.agent.system_prompt_cached = previous_prompt_cache
            if shared_toolset is not None and hasattr(
                shared_toolset, "set_context_token_provider"
            ):
                with contextlib.suppress(Exception):
                    shared_toolset.set_context_token_provider(previous_token_provider)

    agents_md = await load_agents_md(soul.runtime.builtin_args.KIMI_WORK_DIR)
    system_message = system(
        "The user just ran `/init` slash command. "
        "The system has analyzed the codebase and generated an `AGENTS.md` file. "
        f"Latest AGENTS.md file content:\n{agents_md}"
    )
    await soul.context.append_message(Message(role="user", content=[system_message]))


async def cmd_compact(soul: KimiSoul, args: str):
    """Compact the context (optionally with a custom focus, e.g. /compact keep db discussions)"""
    # The soul no longer maintains checkpoints; emptiness is determined from
    # the persisted history itself.
    if not soul.context.history:
        wire_send(TextPart(text="The context is empty."))
        return

    logger.info("Running `/compact`")
    instruction = args.strip()
    try:
        await soul.compact_context(manual=True, custom_instruction=instruction)
    except ManualCompactionError as e:
        # Phase 3 (§5.3): map classified manual-compaction failures to
        # user-facing messages instead of dumping a raw traceback.
        messages = {
            "busy": "Compaction already in progress.",
            "cancelled": "Compaction cancelled.",
            "changed": "History changed during compaction; try again.",
            "summary": "Summary was not smaller than the compacted content.",
            "commit": "Compaction did not commit cleanly.",
            "persistence": "Compaction did not persist cleanly.",
        }
        wire_send(TextPart(text=f"/compact failed: {messages.get(e.code, str(e))}"))
        return
    wire_send(TextPart(text="The context has been compacted."))
    snap = soul.status
    wire_send(
        StatusUpdate(
            context_usage=snap.context_usage,
            context_tokens=snap.context_tokens,
            max_context_tokens=snap.max_context_tokens,
        )
    )


async def cmd_prune(soul: KimiSoul, args: str):
    """Manually trigger context pruning (smart history removal)"""
    logger.info("Running `/prune`")

    if not soul.runtime.config.loop_control.context_pruning_enabled:
        wire_send(TextPart(text="Context pruning is disabled in config."))
        return

    llm = soul.runtime.llm
    max_context = llm.max_context_size if llm else 128_000
    model_name = llm.chat_provider.model_name if llm else None

    history = list(soul.context.history)
    current_turn_index = getattr(soul, "_current_turn_start_history_index", None)
    if not isinstance(current_turn_index, int) or current_turn_index > len(history):
        current_turn_index = None
    cache_floor = getattr(soul, "_cache_depth_floor", None)
    min_cache_prefix_depth = cache_floor(len(history)) if callable(cache_floor) else None
    protected_refs = getattr(soul, "_recently_restored_refs", None) or None
    result = soul.pruner.prune_with_policy(
        history,
        max_context_size=max_context,
        current_step=getattr(soul, "global_step_no", soul.current_step_no),
        current_turn_index=current_turn_index,
        min_cache_prefix_depth=min_cache_prefix_depth,
        protected_refs=protected_refs,
        model=model_name,
    )

    if result.earliest_removed_index is None:
        wire_send(TextPart(text="No prunable content found."))
        return

    await soul.context.replace_history(result.messages)
    refresh_turn_index = getattr(soul, "_refresh_current_turn_start_index", None)
    if callable(refresh_turn_index):
        refresh_turn_index()
    if result.elided:
        indexed = soul.history_index.index_elided(result.elided)
        if indexed > 0:
            soul.history_index.save()
    system_prompt = getattr(soul, "_build_live_system_prompt", soul.agent.get_system_prompt)()
    estimate = getattr(soul, "_estimate_context_tokens", None)
    if callable(estimate):
        await soul.context.update_token_count(estimate(system_prompt))
    baseline = getattr(soul, "_record_estimated_overhead_baseline", None)
    if callable(baseline):
        baseline(system_prompt)

    wire_send(
        TextPart(
            text=f"Context pruned: freed {result.freed_tokens} tokens, "
            f"earliest change at index {result.earliest_removed_index}."
        )
    )
    snap = soul.status
    wire_send(
        StatusUpdate(
            context_usage=snap.context_usage,
            context_tokens=snap.context_tokens,
            max_context_tokens=snap.max_context_tokens,
        )
    )


async def cmd_clear(soul: KimiSoul, args: str):
    """Clear the context"""
    logger.info("Running `/clear`")
    await soul.context.clear()
    on_cleared = getattr(soul, "on_context_cleared", None)
    if callable(on_cleared):
        on_cleared()
    await soul.context.write_system_prompt(soul.agent.get_system_prompt())
    wire_send(TextPart(text="The context has been cleared."))
    snap = soul.status
    wire_send(
        StatusUpdate(
            context_usage=snap.context_usage,
            context_tokens=snap.context_tokens,
            max_context_tokens=snap.max_context_tokens,
        )
    )


def _parse_budget_number(text: str) -> float | None:
    """Parse ``250000`` / ``250k`` / ``2m`` / ``$1.50`` / ``1.5usd``."""
    raw = text.strip().lower().replace(",", "").replace("_", "").replace(" ", "")
    if not raw:
        return None
    if raw.startswith("$"):
        raw = raw[1:]
    if raw.endswith("usd"):
        raw = raw[:-3]
    multiplier = 1.0
    if raw.endswith("k"):
        multiplier = 1_000.0
        raw = raw[:-1]
    elif raw.endswith("m"):
        multiplier = 1_000_000.0
        raw = raw[:-1]
    elif raw.endswith("b"):
        multiplier = 1_000_000_000.0
        raw = raw[:-1]
    try:
        return float(raw) * multiplier
    except ValueError:
        return None


def _reset_budget_guard(soul: KimiSoul) -> None:
    guard = getattr(soul, "_budget_guard", None)
    if guard is None:
        return
    try:
        guard.reset_turn(getattr(soul, "_current_turn_id", None) or None)
    except Exception:
        pass


async def _build_budget_forecast(soul: KimiSoul, prompt: str):
    from kimi_cli.soul.budget_forecast import collect_repo_stats, forecast_task_budget

    work_dir = soul.runtime.session.work_dir
    repo_stats = await asyncio.to_thread(collect_repo_stats, str(work_dir))
    overrides = None
    try:
        from kimi_cli.soul.pricing import pricing_overrides_from_config

        overrides = pricing_overrides_from_config(soul.runtime.config, work_dir)
    except Exception:
        overrides = None
    model = soul.model_name or None
    return await asyncio.to_thread(
        forecast_task_budget,
        prompt,
        repo_stats,
        None,
        work_dir=str(work_dir),
        model=model,
        pricing_overrides=overrides,
    )


async def cmd_budget(soul: KimiSoul, args: str):
    """Show task token/cost usage, limits and forecast; set limits with /budget <tokens>, /budget cost <usd>, /budget off
    """
    from kimi_cli.soul.budget_guard import format_budget_report

    loop_control = soul.runtime.config.loop_control
    ledger = getattr(soul.runtime, "token_ledger", None)
    raw_args = (args or "").strip()
    parts = raw_args.split()

    if parts:
        head = parts[0].lower()
        if head in ("off", "none", "unlimited", "clear"):
            loop_control.task_token_budget = None
            loop_control.task_cost_budget_usd = None
            _reset_budget_guard(soul)
            wire_send(TextPart(text="Task budgets cleared (unlimited)."))
            return
        if head in ("cost", "usd") or raw_args.startswith("$"):
            value = _parse_budget_number(
                " ".join(parts[1:]) if head in ("cost", "usd") else raw_args
            )
            if value is None or value < 0:
                wire_send(TextPart(text="Usage: /budget cost <usd>   (e.g. /budget cost 1.50)"))
                return
            if value == 0:
                loop_control.task_cost_budget_usd = None
                message = "Task cost budget cleared (unlimited)."
            else:
                loop_control.task_cost_budget_usd = float(value)
                message = f"Task cost budget set to ${float(value):.4f}."
            _reset_budget_guard(soul)
            wire_send(TextPart(text=message))
            return
        if head in ("token", "tokens"):
            value = _parse_budget_number(" ".join(parts[1:]))
            if value is None or value < 0:
                wire_send(TextPart(text="Usage: /budget <tokens>   (e.g. /budget 250000 or /budget 2m)"))
                return
            if value == 0:
                loop_control.task_token_budget = None
                message = "Task token budget cleared (unlimited)."
            else:
                loop_control.task_token_budget = int(value)
                message = f"Task token budget set to {int(value):,} tokens."
            _reset_budget_guard(soul)
            wire_send(TextPart(text=message))
            return
        if head == "forecast":
            prompt = " ".join(parts[1:]).strip() or soul._current_turn_user_text or ""
            forecast = await _build_budget_forecast(soul, prompt)
            totals = ledger.totals() if ledger is not None else None
            wire_send(TextPart(text=format_budget_report(totals, loop_control, forecast=forecast)))
            return
        # Bare value: "$1.5" / "1.5" -> cost, integer / k/m suffix -> tokens.
        lowered = raw_args.lower()
        is_cost = raw_args.startswith("$") or "usd" in lowered or (
            "." in raw_args and not lowered.endswith(("k", "m", "b"))
        )
        value = _parse_budget_number(raw_args)
        if value is None or value < 0:
            wire_send(
                TextPart(
                    text=(
                        "Usage: /budget [<tokens> | cost <usd> | forecast [prompt] | off]"
                    )
                )
            )
            return
        if is_cost:
            if value == 0:
                loop_control.task_cost_budget_usd = None
                message = "Task cost budget cleared (unlimited)."
            else:
                loop_control.task_cost_budget_usd = float(value)
                message = f"Task cost budget set to ${float(value):.4f}."
        else:
            if value == 0:
                loop_control.task_token_budget = None
                message = "Task token budget cleared (unlimited)."
            else:
                loop_control.task_token_budget = int(value)
                message = f"Task token budget set to {int(value):,} tokens."
        _reset_budget_guard(soul)
        wire_send(TextPart(text=message))
        return

    totals = ledger.totals() if ledger is not None else None
    turn_totals = None
    if ledger is not None and getattr(soul, "_current_turn_id", ""):
        turn_totals = ledger.totals(turn_id=soul._current_turn_id)
    prompt = soul._current_turn_user_text or ""
    forecast = None
    if prompt:
        try:
            forecast = await _build_budget_forecast(soul, prompt)
        except Exception:
            forecast = None
    wire_send(
        TextPart(
            text=format_budget_report(
                totals, loop_control, turn_totals=turn_totals, forecast=forecast
            )
        )
    )


async def cmd_yolo(soul: KimiSoul, args: str):
    """Toggle YOLO mode (auto-approve all actions)"""

    # Inspect only the yolo flag: afk is independent and is toggled by /afk.
    if soul.runtime.approval.is_yolo_flag():
        soul.runtime.approval.set_yolo(False)
        if soul.runtime.approval.is_afk():
            # Yolo off but afk still on -> tool calls remain auto-approved.
            # Don't mislead the user into thinking approvals just came back.
            wire_send(
                TextPart(
                    text=(
                        "Yolo disabled, but afk is still on — tool calls remain "
                        "auto-approved. Use /afk to turn off afk."
                    )
                )
            )
        else:
            wire_send(TextPart(text="You only die once! Actions will require approval."))
    else:
        soul.runtime.approval.set_yolo(True)
        wire_send(TextPart(text="You only live once! All actions will be auto-approved."))


async def cmd_afk(soul: KimiSoul, args: str):
    """Toggle afk mode (auto-dismiss AskUserQuestion, auto-approve tool calls)"""

    if soul.runtime.approval.is_afk():
        soul.runtime.approval.set_afk(False)
        if soul.runtime.approval.is_yolo_flag():
            wire_send(
                TextPart(
                    text=("afk mode disabled. You are back at the terminal. Yolo is still on.")
                )
            )
        else:
            wire_send(TextPart(text="afk mode disabled. You are back at the terminal."))
    else:
        soul.runtime.approval.set_afk(True)
        wire_send(
            TextPart(
                text=(
                    "afk mode enabled. AskUserQuestion will be auto-dismissed "
                    "and tool calls auto-approved."
                )
            )
        )


async def cmd_add_dir(soul: KimiSoul, args: str):
    """Add a directory to the workspace. Usage: /add-dir <path>. Run without args to list added dirs"""  # noqa: E501
    from kaos.path import KaosPath

    from kimi_cli.utils.path import is_within_directory, list_directory

    args = sanitize_cli_path(args)
    if not args:
        if not soul.runtime.additional_dirs:
            wire_send(TextPart(text="No additional directories. Usage: /add-dir <path>"))
        else:
            lines = ["Additional directories:"]
            for d in soul.runtime.additional_dirs:
                lines.append(f"  - {d}")
            wire_send(TextPart(text="\n".join(lines)))
        return

    path = KaosPath(args).expanduser().canonical()

    if not await path.exists():
        wire_send(TextPart(text=f"Directory does not exist: {path}"))
        return
    if not await path.is_dir():
        wire_send(TextPart(text=f"Not a directory: {path}"))
        return

    # Check if already added (exact match)
    if path in soul.runtime.additional_dirs:
        wire_send(TextPart(text=f"Directory already in workspace: {path}"))
        return

    # Check if it's within the work_dir (already accessible)
    work_dir = soul.runtime.builtin_args.KIMI_WORK_DIR
    if is_within_directory(path, work_dir):
        wire_send(TextPart(text=f"Directory is already within the working directory: {path}"))
        return

    # Check if it's within an already-added additional directory (redundant)
    for existing in soul.runtime.additional_dirs:
        if is_within_directory(path, existing):
            wire_send(
                TextPart(
                    text=f"Directory is already within an added directory `{existing}`: {path}"
                )
            )
            return

    # Validate readability before committing any state changes
    try:
        ls_output = await list_directory(path)
    except OSError as e:
        wire_send(TextPart(text=f"Cannot read directory: {path} ({e})"))
        return

    # Add the directory (only after readability is confirmed)
    soul.runtime.additional_dirs.append(path)

    # Persist to session state
    soul.runtime.session.state.additional_dirs.append(str(path))
    soul.runtime.session.save_state()

    # Inject a system message to inform the LLM about the new directory
    system_message = system(
        f"The user has added an additional directory to the workspace: `{path}`\n\n"
        f"Directory listing:\n```\n{ls_output}\n```\n\n"
        "You can now read, write, search, and glob files in this directory "
        "as if it were part of the working directory."
    )
    await soul.context.append_message(Message(role="user", content=[system_message]))

    wire_send(TextPart(text=f"Added directory to workspace: {path}"))
    logger.info("Added additional directory: {path}", path=path)


async def cmd_export(soul: KimiSoul, args: str):
    """Export current session context to a markdown file"""
    from kimi_cli.utils.export import perform_export

    session = soul.runtime.session
    result = await perform_export(
        history=list(soul.context.history),
        session_id=session.id,
        work_dir=str(session.work_dir),
        token_count=soul.context.token_count,
        args=args,
        default_dir=Path(str(session.work_dir)),
    )
    if isinstance(result, str):
        wire_send(TextPart(text=result))
        return
    output, count = result
    display = shorten_home(KaosPath(str(output)))
    wire_send(TextPart(text=f"Exported {count} messages to {display}"))
    wire_send(
        TextPart(
            text="  Note: The exported file may contain sensitive information. "
            "Please be cautious when sharing it externally."
        )
    )


async def cmd_refresh_env(soul: KimiSoul, args: str):
    """Refresh PATH/PATHEXT from the Windows registry (no restart required)"""
    import platform

    if platform.system() != "Windows":
        wire_send(TextPart(text="This command is only available on Windows."))
        return

    from kimi_cli.utils.environment import refresh_windows_env

    await asyncio.to_thread(refresh_windows_env)
    wire_send(TextPart(text="PATH and PATHEXT have been refreshed from the registry."))


async def cmd_import(soul: KimiSoul, args: str):
    """Import context from a file or session ID"""
    from kimi_cli.utils.export import perform_import

    target = sanitize_cli_path(args)
    if not target:
        wire_send(TextPart(text="Usage: /import <file_path or session_id>"))
        return

    session = soul.runtime.session
    raw_max_context_size = (
        soul.runtime.llm.max_context_size if soul.runtime.llm is not None else None
    )
    max_context_size = (
        raw_max_context_size
        if isinstance(raw_max_context_size, int) and raw_max_context_size > 0
        else None
    )
    result = await perform_import(
        target=target,
        current_session_id=session.id,
        work_dir=session.work_dir,
        context=soul.context,
        max_context_size=max_context_size,
    )
    if isinstance(result, str):
        wire_send(TextPart(text=result))
        return

    source_desc, content_len = result
    wire_send(TextPart(text=f"Imported context from {source_desc} ({content_len} chars)."))
    if source_desc.startswith("file") and is_sensitive_file(Path(target).name):
        wire_send(
            TextPart(
                text="Warning: This file may contain secrets (API keys, tokens, credentials). "
                "The content is now part of your session context."
            )
        )


async def cmd_context(soul: KimiSoul, args: str):
    """Inspect active context usage, breakdown, top items and task spend (/context [--json])"""
    from kimi_cli.soul.context_inspector import (
        collect_context_report,
        render_context_report,
    )

    json_mode = "--json" in (args or "").split()
    try:
        report = collect_context_report(soul)
        text = render_context_report(report, json_mode=json_mode)
    except Exception as exc:  # noqa: BLE001 — inspector must never break the shell
        text = f"/context failed: {exc}"
    wire_send(TextPart(text=text))


async def cmd_rollback(soul: KimiSoul, args: str):
    """Roll back workspace files to a filesystem checkpoint (/rollback [checkpoint_id|--list])"""
    raw = (args or "").strip()
    store = getattr(soul, "fs_checkpoint_store", None)
    if store is None:
        wire_send(TextPart(text="Filesystem checkpoints are unavailable for this session."))
        return
    if raw in ("--list", "list"):
        try:
            items = store.list_checkpoints()
        except Exception as exc:  # noqa: BLE001
            wire_send(TextPart(text=f"/rollback failed: {exc}"))
            return
        if not items:
            wire_send(TextPart(text="No filesystem checkpoints recorded."))
            return
        lines = ["Filesystem checkpoints:"]
        for info in items:
            lines.append(
                f"- `{info.checkpoint_id}` {info.label} (files tracked: {len(info.files)})"
            )
        wire_send(TextPart(text="\n".join(lines)))
        return
    checkpoint_id: str | int | None = raw or None
    if isinstance(checkpoint_id, str) and checkpoint_id.isdigit():
        checkpoint_id = int(checkpoint_id)
    try:
        restore = getattr(soul, "restore_checkpoint", None)
        if callable(restore):
            report = await restore(checkpoint_id)
        else:
            report = await store.restore_checkpoint(checkpoint_id)
    except Exception as exc:  # noqa: BLE001
        wire_send(TextPart(text=f"/rollback failed: {exc}"))
        return
    if report is None:
        wire_send(TextPart(text="/rollback failed: no report returned."))
        return
    wire_send(TextPart(text=report.render()))


async def cmd_summary(soul: KimiSoul, args: str):
    """Show the structured completion report: criteria, changes, checks, risks, cost (/summary [--json])"""
    from kimi_cli.soul.context_inspector import (
        get_soul_completion_report,
        render_completion_report,
    )

    json_mode = "--json" in (args or "").split()
    try:
        report = get_soul_completion_report(soul)
        text = render_completion_report(report, json_mode=json_mode)
    except Exception as exc:  # noqa: BLE001
        text = f"/summary failed: {exc}"
    wire_send(TextPart(text=text))


async def cmd_skill_save(soul: KimiSoul, args: str):
    """Promote an extracted solution recipe candidate to .agents/skills/ (/skill-save [candidate_id])"""
    from kimi_cli.memory.lifecycle import (
        load_skill_candidates,
        promote_skill_candidate,
    )

    runtime = getattr(soul, "runtime", None) or getattr(soul, "_runtime", None)
    session = getattr(runtime, "session", None)
    if session is None:
        wire_send(TextPart(text="No active session available."))
        return
    session_dir = getattr(session, "dir", None)
    work_dir = getattr(session, "work_dir", None)
    raw = (args or "").strip()
    candidates = load_skill_candidates(session_dir)
    if not raw:
        if not candidates:
            wire_send(TextPart(text="No solution candidates saved for this session."))
            return
        lines = [
            "Solution candidates (run /skill-save <candidate_id> to promote to .agents/skills/):"
        ]
        for cand in candidates[-10:]:
            lines.append(
                f"- `{cand.get('candidate_id')}` {cand.get('name')} — "
                f"{str(cand.get('description') or '')[:120]}"
            )
        wire_send(TextPart(text="\n".join(lines)))
        return
    candidate_id = raw.split()[0]
    _path, message = promote_skill_candidate(
        session_dir, work_dir, candidate_id
    )
    wire_send(TextPart(text=message))


COMMANDS: dict[str, SoulSlashCmdFunc] = {
    "init": cmd_init,
    "compact": cmd_compact,
    "prune": cmd_prune,
    "clear": cmd_clear,
    "budget": cmd_budget,
    "yolo": cmd_yolo,
    "afk": cmd_afk,
    "add-dir": cmd_add_dir,
    "export": cmd_export,
    "refresh-env": cmd_refresh_env,
    "import": cmd_import,
    "context": cmd_context,
    "rollback": cmd_rollback,
    "summary": cmd_summary,
    "skill-save": cmd_skill_save,
}
"""Primary command name -> handler."""

ALIASES: dict[str, str] = {
    "reset": "clear",
}
"""Alias -> primary command name."""


def find_command(name: str) -> SoulSlashCmdFunc | None:
    """Resolve a (possibly aliased) command name to its handler."""
    return COMMANDS.get(ALIASES.get(name, name))


def list_command_infos() -> list[SlashCommandInfo]:
    """Public descriptions of all soul slash commands (for wire/ACP clients)."""
    alias_map: dict[str, list[str]] = {}
    for alias, canonical in ALIASES.items():
        alias_map.setdefault(canonical, []).append(alias)
    return [
        SlashCommandInfo(
            name=name,
            description=(func.__doc__ or "").strip(),
            aliases=tuple(alias_map.get(name, ())),
        )
        for name, func in COMMANDS.items()
    ]
