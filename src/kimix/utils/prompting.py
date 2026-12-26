import asyncio
import contextlib
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import orjson
import kimix.base as base
from kaos.path import KaosPath
from kimi_agent_sdk import Session
from kimi_cli.config import cli_goal_mode
from kosong.chat_provider import APIStatusError
from kimi_cli.llm import LoopDetectedError, TextLoopDetector, format_loop_fallback_text, stream_loop_guard
from kimi_cli.soul import RunCancelled
from kimi_cli.soul.budget_guard import BudgetExceededError
from kimi_cli.wire.types import ReasoningBegin
from kosong.message import ContentPart, TextPart, ThinkPart
from kimix.ui.printing import Color, MessageType, Style
from kimix.ui.stream import (
    finish_streamed_line,
    print_agent_json,
    print_agent_json_flush_text,
    print_transition_usage,
)
from kimix.utils._globals import _cli_exit_on_interrupt
from kimix.utils.event_loop import run_in_daemon_thread, run_on_event_loop
from kimix.utils.session import (
    _create_default_session,
    _create_default_session_async,
    _create_session_async,
    _print_usage,
    close_session_async,
)
from kimix.utils.system_prompt import SystemPromptType


def _read_subagent_state(path: Path) -> dict[str, Any]:
    """Read a subagent state file, returning an empty dict on missing/corrupt data."""
    import orjson

    if not path.exists():
        return {}
    try:
        data = orjson.loads(path.read_text(encoding="utf-8"))
    except (orjson.JSONDecodeError, OSError, UnicodeDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _get_session_todos(session: Session) -> list[Any]:
    """Return the unified todo list for a session (root or subagent).

    Mirrors the persistence split in ``kimi_cli.tools.todo.TodoList``: root
    sessions store todos in ``SessionState`` and subagent sessions store them
    in a separate ``state.json`` under the subagent instance directory.
    Subagent items are returned as ``SimpleNamespace`` objects so callers can
    use ``getattr`` uniformly; root items keep their native shape (dicts or
    objects), which the existing render/export paths already handle.
    """
    cli = getattr(session, "_cli", None)
    if cli is None:
        return []
    runtime = getattr(cli, "_runtime", None)
    role = getattr(runtime, "role", "root") if runtime is not None else "root"
    if role == "root":
        state = getattr(getattr(cli, "session", None), "state", None)
        if state is None:
            return []
        return getattr(state, "todos", None) or []
    subagent_store = getattr(runtime, "subagent_store", None)
    subagent_id = getattr(runtime, "subagent_id", None)
    if subagent_store is None or subagent_id is None:
        return []
    state_file = subagent_store.instance_dir(subagent_id) / "state.json"
    data = _read_subagent_state(state_file)
    raw_todos = data.get("todos", []) if isinstance(data.get("todos"), list) else []
    todos: list[Any] = []
    for t in raw_todos:
        children_raw = t.get("children", None) or []
        children_ns = [
            SimpleNamespace(title=st.get("title", ""), status=st.get("status", ""), notes=st.get("notes", None))
            for st in children_raw
        ]
        todos.append(
            SimpleNamespace(
                title=t.get("title", ""),
                status=t.get("status", ""),
                notes=t.get("notes", None),
                children=children_ns,
            )
        )
    return todos


def _set_session_todos(session: Session, todos: list[Any]) -> None:
    """Persist a todo list for the session (root or subagent).

    Mirrors the persistence split in ``kimi_cli.tools.todo.TodoList``: root
    sessions store todos in ``SessionState`` and subagent sessions store them
    in a separate ``state.json`` under the subagent instance directory. The
    in-memory ``SessionState.todos`` is updated for every role; persistence is
    skipped when the runtime is unavailable (same as the original logic).
    """
    cli = getattr(session, "_cli", None)
    if cli is None:
        return
    state = getattr(getattr(cli, "session", None), "state", None)
    if state is not None and hasattr(state, "todos"):
        state.todos = todos
    runtime = getattr(cli, "_runtime", None)
    if runtime is None:
        return
    if getattr(runtime, "role", "root") == "root":
        # Root session: persist through SessionState.save_state.
        cli_session = getattr(cli, "session", None)
        if cli_session is not None and hasattr(cli_session, "save_state"):
            cli_session.save_state()
    else:
        # Subagent session: persist to the subagent state file.
        subagent_store = getattr(runtime, "subagent_store", None)
        subagent_id = getattr(runtime, "subagent_id", None)
        if subagent_store is None or subagent_id is None:
            return
        from kimi_cli.utils.io import atomic_json_write

        state_file = subagent_store.instance_dir(subagent_id) / "state.json"
        state_file.parent.mkdir(parents=True, exist_ok=True)
        data = _read_subagent_state(state_file)
        data["todos"] = todos
        atomic_json_write(data, state_file)


async def steer_session(session: Session, content: str | list[ContentPart]) -> bool:
    """Push a follow-up message into a running agent session.

    Resolves the session's ``KimiSoul`` (via ``session._cli.soul``) and injects
    *content* as a user message, interrupting the currently streaming step when
    the session is mid-turn (including while reasoning/text parts are still
    printing). The injection happens at the message/context layer, above the
    providers, so it works with every backend provider.

    Returns ``True`` when the content was delivered to a running soul; ``False``
    when no soul can be resolved from the session or the soul is idle.
    """
    from kimi_cli.soul.steer import Steer

    steer = Steer.from_session(session)
    if steer is None:
        return False
    return await steer.push(content)


def steer_session_sync(session: Session, content: str | list[ContentPart]) -> bool:
    """Synchronous wrapper around :func:`steer_session` for non-async callers.

    Only call this from a thread other than the one running the session's event
    loop — blocking the loop's own thread would deadlock.
    """
    from kimi_cli.soul.steer import Steer

    steer = Steer.from_session(session)
    if steer is None:
        return False
    return steer.push_sync(content)


async def _maybe_build_todo_reminder(session: Session, *, strong: bool = False) -> str | None:
    cli = getattr(session, "_cli", None)
    if cli is None:
        return None

    toolset = getattr(getattr(getattr(cli, "soul", None), "agent", None), "toolset", None)
    if toolset is None:
        return None

    try:
        todo_tool = toolset.find("todo_list")
    except Exception:
        return None
    if todo_tool is None:
        return None
    runtime = getattr(cli, "_runtime", None)
    todos = _get_session_todos(session)

    if not todos:
        return None

    if all(getattr(todo, "status", None) == "done" for todo in todos):
        return None

    lines = []
    # Inject the original user request as context so the agent remembers
    # what it was working on when it reviews unfinished todos.
    current_prompt = getattr(runtime, "current_prompt", None) if runtime is not None else None
    if current_prompt:
        # Truncate long prompts to avoid flooding the reminder with raw content.
        if len(current_prompt) > 200:
            current_prompt = current_prompt[:100] + "..." + current_prompt[-100:]
        lines.append(f"Original request: {current_prompt}")
        lines.append("")
    if strong:
        lines.append(
            "CRITICAL: Unfinished todo items remain. Mark every remaining item `completed` with `todo_list` (mode='merge') before ending this session. Do not declare completion or run final verification until the todo list is empty or all entries show `[completed]`."
        )
    else:
        lines.append(
            "You have unfinished todo items. Update statuses with `todo_list` (mode='merge') and mark every pending/in-progress item `completed` before finishing."
        )

    def _render_todo(item: Any, indent: int = 0) -> None:
        title = getattr(item, "title", "") if not isinstance(item, dict) else item.get("title", "")
        status = getattr(item, "status", "") if not isinstance(item, dict) else item.get("status", "")
        # Skip todos already marked as done
        if status == "done":
            return
        notes = getattr(item, "notes", None) if not isinstance(item, dict) else item.get("notes", None)
        prefix = "  " * indent
        if notes:
            lines.append(f"{prefix}- [{status}] {title}  Notes: {notes}")
        else:
            lines.append(f"{prefix}- [{status}] {title}")
        # Render children recursively (skip done children)
        children = getattr(item, "children", None) if not isinstance(item, dict) else item.get("children", None)
        for child in children or []:
            _render_todo(child, indent + 1)

    for todo in todos:
        _render_todo(todo)
    return "\n".join(lines)


def _get_cli_closing_reminder_rounds(session: Session) -> int:
    """Allow bounded todo follow-ups only for the explicit goal prompt."""
    if not cli_goal_mode.get():
        return 0
    cli = getattr(session, "_cli", None)
    soul = getattr(cli, "soul", None) if cli is not None else None
    loop_control = getattr(soul, "_loop_control", None)
    rounds = getattr(loop_control, "cli_closing_reminder_rounds", None)
    return rounds if isinstance(rounds, int) and rounds > 0 else 1


async def _clear_session_todos(session: Session) -> None:
    """Clear both in-memory and persisted todo content for the session."""
    cli = getattr(session, "_cli", None)
    if cli is None:
        return

    state = getattr(getattr(cli, "session", None), "state", None)
    if state is None:
        return

    _set_session_todos(session, [])


async def _export_session_todos(session: Session, path: Path) -> None:
    """Export the session's current todo list to ``path`` as JSON."""
    cli = getattr(session, "_cli", None)
    if cli is None:
        return

    toolset = getattr(getattr(getattr(cli, "soul", None), "agent", None), "toolset", None)
    if toolset is None:
        return

    try:
        todo_tool = toolset.find("todo_list")
    except Exception:
        return
    if todo_tool is None:
        return

    todos = _get_session_todos(session)

    export_data: list[dict[str, Any]] = []
    for todo in todos:
        if isinstance(todo, dict):
            exp_entry: dict[str, Any] = {
                "title": todo.get("title", ""),
                "status": todo.get("status", ""),
            }
            children_raw = todo.get("children", None)
            if children_raw:
                exp_entry["children"] = [
                    {"title": st.get("title", ""), "status": st.get("status", "")}
                    for st in children_raw
                ]
            export_data.append(exp_entry)
        else:
            exp_entry: dict[str, Any] = {
                "title": getattr(todo, "title", ""),
                "status": getattr(todo, "status", ""),
            }
            children_raw = getattr(todo, "children", None)
            if children_raw:
                exp_entry["children"] = [
                    {"title": getattr(st, "title", ""), "status": getattr(st, "status", "")}
                    for st in children_raw
                ]
            export_data.append(exp_entry)
    if not export_data:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(orjson.dumps(export_data).decode("utf-8"), encoding="utf-8")
    except Exception as exc:
        base.print_error(f"Failed to export todo list to {path}: {exc}")


def _session_closed(session: Any) -> bool:
    """True when *session* was closed (its conversation no longer exists).

    ``_closed`` is compared with ``is True`` so a test double answering every
    attribute with a truthy mock is not mistaken for a closed session.
    """
    return getattr(session, "_closed", False) is True


def _provider_key(provider_dict: dict[str, Any]) -> tuple:
    """Build a hashable identity key for a provider_dict.

    Used to detect whether a backup provider is already the active one,
    preventing redundant provider switches.
    """
    return (
        provider_dict.get("type"),
        provider_dict.get("model"),
        provider_dict.get("url") or provider_dict.get("base_url"),
    )


def _record_step_usage(session: Session, message: Any) -> None:
    """Append a step's provider-reported usage to the active api key's ledger.

    ``StatusUpdate`` carries the exact ``TokenUsage`` of the LLM call (input,
    cached input, output) plus the stream throughput measured inside
    ``kosong.generate``.  Accounting runs for every wire message before any
    display handling, so ``/usage`` stays accurate even when a turn is later
    cancelled or a provider fails mid-stream.

    Never raises: usage accounting is observability, never control flow.
    """
    token_usage = getattr(message, "token_usage", None)
    if token_usage is None:
        return
    # The soul already recorded this step (StatusUpdate.usage_recorded=True);
    # skip the duplicate so the per-key ledger is not double-counted.
    if getattr(message, "usage_recorded", False) is True:
        return
    provider_dict = _get_active_provider_dict(session)
    if not provider_dict:
        return
    try:
        from kimix.utils.api_usage import record_token_usage

        record_token_usage(
            provider_dict,
            token_usage=token_usage,
            stream_seconds=getattr(message, "stream_seconds", None),
            tokens_per_second=getattr(message, "tokens_per_second", None),
            dedup_key=getattr(message, "message_id", None),
        )
    except Exception:  # pragma: no cover - ledger I/O must never break a turn
        pass


async def _rotate_api_key_after_failure(session: Session, error: BaseException | None) -> bool:
    """Switch the session to the next account of the same URL, if it helps.

    Called once the current account has exhausted its retries with a retryable
    HTTP/connection failure.  A second account on the *same* endpoint is a much
    cheaper failover than a different ``backup`` provider (same model, same
    context window, same tool schema), so it is tried first.

    Returns True when a usable new account is now active.
    """
    if not _switches_api_key(error):
        return False
    try:
        from kimix.utils.api_keys import api_key_count, resolve_index, rotate_api_key

        provider_dict = _get_active_provider_dict(session)
        if not provider_dict or api_key_count(provider_dict) < 2:
            return False
        tried = getattr(session, "_kimix_tried_api_keys", None)
        if not isinstance(tried, set):
            tried = set()
            with contextlib.suppress(Exception):
                session._kimix_tried_api_keys = tried
        tried.add(resolve_index(provider_dict))
        new_index = await rotate_api_key(session, exclude=tried)
        if new_index is None:
            return False
        tried.add(new_index)
        base._stream.colorful_print_word(
            f"Switching to API key #{new_index} on the same endpoint\n",
            fg=Color.BRIGHT_YELLOW, styles=[Style.BOLD], require_new_line=True,
        )
        return True
    except Exception:  # pragma: no cover - rotation must never mask the real error
        return False


def _switches_api_key(error: BaseException | None) -> bool:
    """Whether *error* is the kind that another account can fix."""
    from kimix.utils.api_keys import should_rotate_api_key

    return should_rotate_api_key(error)


def _reset_tried_api_keys(session: Session) -> None:
    """Forget the accounts tried during the previous prompt (fresh turn)."""
    with contextlib.suppress(Exception):
        session._kimix_tried_api_keys = set()


def _get_active_provider_dict(session: Session) -> dict[str, Any] | None:
    """Return the provider_dict currently active on the session.

    Reads from session custom_data, then session custom_config, then
    falls back to base._default_provider.
    """
    data = session.get_custom_data() if hasattr(session, "get_custom_data") else None
    if data is not None:
        active = data.get("_active_provider_dict")
        if active is not None:
            return active
    custom_config = session.get_custom_config() if hasattr(session, "get_custom_config") else None
    if custom_config is not None:
        configured = custom_config.get("provider_dict")
        if configured is not None:
            return configured
    return base._default_provider


def _set_active_provider_dict(session: Session, provider_dict: dict[str, Any]) -> None:
    """Record the active provider_dict on the session for failover tracking."""
    data = session.get_custom_data() if hasattr(session, "get_custom_data") else None
    if data is not None:
        data["_active_provider_dict"] = provider_dict


async def _switch_session_provider(
    session: Session,
    provider_dict: dict[str, Any],
) -> bool:
    """Switch the session to a backup provider and resume the session with it.

    Builds a new Config + LLM from *provider_dict*, updates ``custom_config``
    and active-provider tracking, and — when the session supports ``_restart``
    (a real SDK ``Session``) — updates ``_create_kwargs`` and restarts the
    session with ``resumed=True`` so context, state, and wire history are
    preserved under the new provider. For lightweight test doubles without
    ``_restart``, closes the old chat provider and swaps ``runtime.llm`` /
    ``runtime.config`` in place.

    Returns True if the switch succeeded, False if the LLM could not be built.
    """
    from kimix.utils.config import _create_config
    from kimi_cli.llm import create_llm

    cli = getattr(session, "_cli", None)
    if cli is None:
        return False
    soul = getattr(cli, "soul", None)
    if soul is None:
        return False
    runtime = getattr(soul, "runtime", None) or getattr(soul, "_runtime", None)
    if runtime is None:
        return False

    # Build Config + LLM from backup provider_dict
    cfg, _ = _create_config(provider_dict)
    if cfg.model is None or cfg.provider is None:
        return False

    new_llm = create_llm(
        cfg.provider,
        cfg.model,
        session_id=getattr(getattr(cli, "session", None), "id", None),
        thinking=base._default_thinking,
        oauth=getattr(runtime, "oauth", None),
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        top_k=cfg.top_k,
        thinking_effort=cfg.thinking_effort,
        opencode=cfg.opencode is True,
    )
    if new_llm is None:
        return False

    # Update custom_config so sub-agent spawning and session restarts pick up
    # the new provider (drop any stale primary chat_provider override).
    custom_config = session.get_custom_config() if hasattr(session, "get_custom_config") else None
    if custom_config is not None:
        custom_config["provider_dict"] = provider_dict
        custom_config.pop("chat_provider", None)

    # Track active provider for subsequent prompts and restarts
    _set_active_provider_dict(session, provider_dict)

    restart_fn = getattr(session, "_restart", None)
    if callable(restart_fn):
        create_kwargs = getattr(session, "_create_kwargs", None)
        if isinstance(create_kwargs, dict):
            create_kwargs["config"] = cfg
            create_kwargs["llm"] = None
            create_kwargs["model_name"] = None
        try:
            await restart_fn(config=cfg, llm=new_llm, model_name=None)
            return True
        except Exception as exc:
            from kimix.ui.printing import print_debug

            print_debug(f"Session._restart during backup failover failed ({exc}); falling back to in-place swap")

    # In-place fallback (for mock sessions without _restart or if _restart failed)
    old_llm = getattr(runtime, "llm", None)
    if old_llm is not None:
        old_provider = getattr(old_llm, "chat_provider", None)
        aclose = getattr(old_provider, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass

    runtime.llm = new_llm
    if hasattr(runtime, "config"):
        runtime.config = cfg
    ctx = getattr(soul, "_context", None)
    if ctx is not None and hasattr(ctx, "model_name"):
        ctx.model_name = new_llm.model_name
    return True


# ---------------------------------------------------------------------------
# Collapsed reasoning display (``show_thinking_stream = false``)
# ---------------------------------------------------------------------------

_THINKING_DOT_INTERVAL = 3.0
"""Seconds between liveness dots while a reasoning block is collapsed.

One dot per interval is what tells the user the stream is alive (the model is
still thinking) instead of stuck; tests shorten it.
"""

_THINKING_DOTS_PER_LINE = 12
"""Dots per ``thinking...`` line before a fresh line is started.

Keeps a very long reasoning phase from growing one endless, wrapping line: a
new ``thinking...`` group every ``_THINKING_DOTS_PER_LINE * _THINKING_DOT_INTERVAL``
seconds still proves liveness, at one short line at a time.
"""


def _session_runtime_config(session: Any) -> Any:
    """Best-effort lookup of the live ``Config`` object backing *session*.

    ``kimi_agent_sdk.Session`` exposes the CLI as ``_cli`` and the live config
    hangs off ``soul.agent.runtime.config`` — the same object
    :func:`_switch_session_provider` patches in place on provider failover, so
    reading it sees switches made mid-conversation.  Returns ``None`` for
    lightweight test doubles, which is what the callers' fallbacks are for.
    """
    cli = getattr(session, "_cli", None)
    soul = getattr(cli, "soul", None) if cli is not None else None
    if soul is None:
        return None
    agent = getattr(soul, "agent", None)
    runtime = getattr(agent, "runtime", None) if agent is not None else None
    if runtime is None:
        runtime = getattr(soul, "runtime", None) or getattr(soul, "_runtime", None)
    if runtime is None:
        return None
    return getattr(runtime, "config", None)


def _config_default_show_thinking_stream() -> bool:
    """The ``Config`` schema default, so the fallback never drifts from the field."""
    from kimi_cli.config import Config

    return bool(Config.model_fields["show_thinking_stream"].default)


def _session_request_started_at(session: Any) -> float | None:
    """``time.monotonic()`` when *session*'s soul issued its latest LLM request.

    ``KimiSoul.last_request_started_at`` is stamped immediately before the
    request is handed to the chat provider, so it is the honest start of the
    window a reasoning block's tokens/second has to be measured over: measuring
    from the block's first streamed chunk would drop the provider's
    time-to-first-token (the prefill of the whole prompt) out of the rate.

    Returns ``None`` for test doubles, remote sessions and souls that do not
    expose the stamp — callers then fall back to the block's first chunk, i.e.
    the previous measurement.
    """
    cli = getattr(session, "_cli", None)
    soul = getattr(cli, "soul", None) if cli is not None else None
    if soul is None:
        return None
    started_at = getattr(soul, "last_request_started_at", None)
    # ``bool`` is an ``int``; a flag is not a timestamp.
    if isinstance(started_at, bool) or not isinstance(started_at, (int, float)):
        return None
    return float(started_at)


def _resolve_show_thinking_stream(
    session: Any, *, override: bool | None = None
) -> bool:
    """Resolve the effective ``show_thinking_stream`` setting for *session*.

    ``override`` is the prompt API's ``show_thinking_stream`` argument: when it
    is a bool it wins over every session-derived value, which is how a caller
    that drives *another* agent's session (``subagent``) makes the child print
    reasoning exactly like the session that spawned it.  ``None`` means "not
    specified" and keeps the normal resolution.

    Precedence: ``override`` → the live ``Config`` → the raw ``custom_config``
    mapping → the ``Config`` schema default (False).  Non-bool values (mock
    sessions) fall through, so a test double can never accidentally turn full
    reasoning streaming back on.
    """
    if isinstance(override, bool):
        return override
    value = getattr(_session_runtime_config(session), "show_thinking_stream", None)
    if isinstance(value, bool):
        return value
    try:
        custom_config = (
            session.get_custom_config() if hasattr(session, "get_custom_config") else None
        )
    except Exception:
        custom_config = None
    if isinstance(custom_config, dict):
        raw = custom_config.get("show_thinking_stream")
        if isinstance(raw, bool):
            return raw
    return _config_default_show_thinking_stream()


def _count_thinking_tokens(text: str) -> int:
    """Token estimate for one reasoning block (the shared language-aware counter)."""
    if not text:
        return 0
    try:
        from kimi_cli.utils.tokens import count_tokens

        return count_tokens(text)
    except Exception:  # counting must never break the prompt loop
        return max(len(text) // 4, 1)


def _format_thinking_summary(tokens: int, elapsed: float) -> str:
    """One-line ``<tokens> tokens, <tps> tps`` summary of a reasoning block.

    The rate is the one number this display can honestly produce: *elapsed* is
    the window this client spent on the request up to the end of the reasoning
    block.  It starts when the LLM request was issued — the soul stamps that
    instant right before handing the request to the provider, see
    ``KimiSoul.last_request_started_at`` — and ends with the block's last
    reasoning chunk.  Starting the clock at the block's first chunk instead
    (the old behaviour) left the provider's time-to-first-token out of the
    denominator: prefill of the whole prompt can idle for seconds on a long
    context, so the same model looked arbitrarily faster the slower it
    prefilled.  ``tokens / elapsed`` is therefore the end-to-end throughput of
    the request's reasoning part.  The block ends mid-response (text or tool
    calls may follow), so it is reported where that reasoning is displayed
    instead of as a second line printed after the step.
    """
    tps = tokens / elapsed if elapsed > 0 else 0.0
    return f" {tokens:,} tokens, {tps:.1f} tps\n"


class _ThinkingIndicator:
    """Collapse a reasoning block into ``thinking...``, dots and a token summary.

    Used when ``show_thinking_stream`` is off.  The reasoning text itself is
    never printed — this is a *display* setting, so programmatic
    ``output_function`` consumers still receive every ``ThinkPart``.  What the
    user sees is:

    ``thinking...``        once when the block starts, and again after every
                           ``_THINKING_DOTS_PER_LINE`` dots so one line never
                           runs away
    ``.``                  one dot every ``_THINKING_DOT_INTERVAL`` seconds
    `` 1,234 tokens, 56.7 tps``  once, on a single line, when the block ends

    The block opens either on the soul's ``ReasoningBegin`` signal (emitted as
    soon as the backend starts reasoning, even while ``merge_wire_messages=True``
    is still buffering the ``ThinkPart`` chunks) or, for streams without that
    signal, on the first ``ThinkPart``.

    so a long reasoning phase still proves the stream is alive, and its cost and
    throughput are reported in one short line — the only place a rate is
    printed.  The rate is measured from the *request* that produced the block
    (the soul stamps it, see :func:`_session_request_started_at`) to the block's
    last reasoning chunk, so the provider's prefill / time-to-first-token is
    inside the window instead of being dropped from the denominator.  The
    ``Context usage`` banner of the text → thinking → tool-calling
    block switch is printed as usual — but only once the assistant output is
    done: neither reasoning nor text is ever *opened* by a banner, so collapsing
    reasoning never hides it, the reasoning block is never opened with one, and
    a thinking → text → tool step keeps a single banner, right before the tool
    call.
    """

    def __init__(
        self,
        session: Any = None,
        output_function: Callable[[str, MessageType], Any] | None = None,
        *,
        enabled: bool = True,
        format_output: bool = False,
    ) -> None:
        self.session = session
        self.output_function = output_function
        self.enabled = enabled
        self.format_output = format_output
        self._active = False
        self._chunks: list[str] = []
        self._heartbeat: asyncio.Task[None] | None = None
        self._dots = 0
        self._dots_in_line = 0
        self._window_started_at: float | None = None

    @property
    def active(self) -> bool:
        """True while a collapsed reasoning block is open."""
        return self._active

    def start(self) -> None:
        """Open the indicator as soon as the backend starts reasoning.

        Idempotent while a block is open, and a no-op when the indicator is
        disabled or the terminal is quiet.
        """
        if not self.enabled or base._quiet or self._active:
            return
        self._begin()

    def absorb(self, message: Any) -> bool:
        """Collapse *message* when it is a reasoning signal or reasoning text.

        Returns ``True`` when the message was consumed and must not be rendered;
        ``False`` means "render it normally".  ``ReasoningBegin`` opens the
        block immediately (before any merged ``ThinkPart`` arrives); any other
        non-reasoning message closes the open block first, so the summary always
        lands before the next line of output.
        """
        if not self.enabled or base._quiet:
            return False
        if isinstance(message, ReasoningBegin):
            self.start()
            return True
        if not isinstance(message, ThinkPart) or message.encrypted:
            self.finish()
            return False
        if not self._active:
            self._begin()
        self._chunks.append(message.think)
        # Display-only setting: programmatic consumers (SSE feeds, CoT
        # extraction) still receive every reasoning chunk, in wire order.
        if self.output_function is not None:
            self.output_function(message.think, MessageType.Thinking)
        return True

    def _begin(self) -> None:
        self._active = True
        # The measurement window starts at the *request*, not at this block's
        # first chunk: the provider's time-to-first-token (prefill of the whole
        # prompt) is part of the wait the rate has to describe. The soul stamps
        # that instant right before it issues the request; sessions that expose
        # no stamp (test doubles, remote wires) keep the first-chunk fallback.
        # A stamp newer than the first chunk can only belong to a *later*
        # request (the consumer lagged behind the wire), so it is not usable
        # either — trust the anchor only while it precedes the block.
        first_chunk_at = time.monotonic()
        request_started_at = _session_request_started_at(self.session)
        self._window_started_at = (
            request_started_at
            if request_started_at is not None and request_started_at <= first_chunk_at
            else first_chunk_at
        )
        self._dots = 0
        self._dots_in_line = 0
        # Never append the indicator to a half-open "⚡ tool" line, and never
        # print it ahead of assistant text that is still buffered.  With
        # parallel tool calls several such lines can be in flight at once
        # (each call owns its own printing record — see
        # ``kimix.ui.stream._ToolCallStreams``); this flushes every one of them
        # in arrival order before the indicator takes the terminal.
        finish_streamed_line(self.session, self.output_function, self.format_output)
        # Record ``Thinking`` as the current block type exactly as the
        # streaming path does.  This call prints no banner itself (the banner
        # only closes the assistant output, so neither reasoning nor text is
        # opened with one), but recording the type is what makes the following
        # tool switch print its own banner — after the reasoning block and after
        # any text that follows it, never before.
        print_transition_usage(self.session, MessageType.Thinking)
        self._print_header()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:  # no running loop: liveness dots are best-effort
            loop = None
        if loop is not None:
            self._heartbeat = loop.create_task(self._beat())

    def _print_header(self) -> None:
        base._stream.colorful_print_word(
            "thinking...",
            fg=Color.BRIGHT_CYAN,
            require_new_line=True,
            flush=True,
        )

    async def _beat(self) -> None:
        """Print one dot per ``_THINKING_DOT_INTERVAL`` until the block ends."""
        while True:
            await asyncio.sleep(_THINKING_DOT_INTERVAL)
            if not self._active:
                return
            self._tick()

    def _tick(self) -> None:
        self._dots += 1
        self._dots_in_line += 1
        if self._dots_in_line > _THINKING_DOTS_PER_LINE or not base._stream.own_line_open():
            # Start a new group instead of growing one endless, wrapping line.
            # Also reprint the header when another agent's thread took over
            # the shared terminal line in between — a bare "." would
            # otherwise glue itself into the foreign agent's output.
            self._dots_in_line = 1
            self._print_header()
            return
        base._stream.colorful_print_word(
            ".", fg=Color.BRIGHT_CYAN, require_new_line=False, flush=True
        )

    def finish(self) -> None:
        """Close the open block: cancel the heartbeat and print its summary line."""
        task, self._heartbeat = self._heartbeat, None
        if task is not None:
            task.cancel()
        if not self._active:
            return
        self._active = False
        started_at, self._window_started_at = self._window_started_at, None
        # The window closes with the block's last reasoning chunk (the block is
        # closed by the next non-reasoning message), so it spans
        # request → end of reasoning and carries the provider's prefill.
        elapsed = time.monotonic() - started_at if started_at is not None else 0.0
        text = "".join(self._chunks)
        self._chunks.clear()
        tokens = _count_thinking_tokens(text)
        base._stream.colorful_print_word(
            _format_thinking_summary(tokens, elapsed),
            fg=Color.BRIGHT_CYAN,
            # Append the summary to this block's own dots line; start a fresh
            # line instead when another agent's thread owns the open terminal
            # line (or none is open) — the summary must never glue itself
            # onto a foreign agent's half-written output.
            require_new_line=not base._stream.own_line_open(),
            flush=True,
        )


async def _run_prompt_attempts(
    session: Session,
    prompt_str: str,
    output_function: Callable[[str, MessageType], Any] | None,
    cancel_callable: Callable[[], bool] | None,
    merge_wire_messages: bool,
    info_print: bool,
    format_output: bool,
    deadline: float | None,
    label: str = "Start...",
    show_thinking_stream: bool | None = None,
) -> None:
    """Run a single prompt with up to max_retries attempts on the CURRENT provider.

    ``show_thinking_stream`` is the prompt API's reasoning-display switch: True
    streams the raw reasoning text, False collapses it to the ``thinking...``
    indicator, None resolves it from *session* (live ``Config`` → custom config
    → schema default).

    Raises on failure (TimeoutError, APIStatusError, or after exhausting retries).
    Returns normally on success (after printing usage info).
    """
    max_retries = 3
    # ``show_thinking_stream = false`` collapses reasoning to a liveness
    # indicator; the raw text is still delivered to ``output_function``.
    effective_show_thinking_stream = _resolve_show_thinking_stream(
        session, override=show_thinking_stream
    )

    async def _run_prompt_iter():
        # The CLI consumes the wire in its own task, outside the soul's
        # per-request context. Honor the same session-level opt-out here.
        soul = getattr(getattr(session, "_cli", None), "soul", None)
        control = getattr(soul, "_loop_control", None)
        enabled = getattr(control, "stream_loop_guard_enabled", stream_loop_guard.get())
        with stream_loop_guard.set(enabled):
            await _consume_stream()

    async def _consume_stream():
        # Separate detectors per channel (reasoning vs text), reset at every
        # non-content wire boundary (step begin, reasoning begin, tool calls,
        # interruptions, etc.). One shared detector across the whole prompt
        # concatenated reasoning with text and chained words/sentences/blocks
        # across tool calls and steps — and kept partial repeats from loops
        # already aborted and nudge-recovered in-soul, causing false positives.
        active_detector: TextLoopDetector | None = None
        detect_loops = TextLoopDetector.enabled()
        active_channel = ""
        indicator = _ThinkingIndicator(
            session,
            output_function,
            enabled=not effective_show_thinking_stream,
            format_output=format_output,
        )
        try:
            async for message in session.prompt(prompt_str, merge_wire_messages=merge_wire_messages):
                if cancel_callable is not None and cancel_callable():
                    session.cancel()
                    break
                # Provider-reported usage of this step: append it to the active
                # api key's ledger before any other handling, so ``/usage``
                # accounts for failed/partial turns too.
                _record_step_usage(session, message)
                loop_text: str | None = None
                loop_channel = ""
                if isinstance(message, TextPart):
                    loop_text = message.text
                    loop_channel = "text"
                elif isinstance(message, ThinkPart) and not message.encrypted:
                    loop_text = message.think
                    loop_channel = "reasoning"
                if loop_text is None or loop_channel != active_channel:
                    # Channel switch or non-content boundary: never carry
                    # partial runs/buffers from one segment into another.
                    active_detector = None
                    active_channel = loop_channel if loop_text is not None else ""
                if detect_loops and loop_text is not None:
                    if active_detector is None:
                        active_detector = TextLoopDetector.from_env()
                    if active_detector is not None and active_detector.feed(loop_text):
                        reason = active_detector.last_reason or "excessive repetition"
                        raise LoopDetectedError(
                            f"LLM provider loop detected in {loop_channel} stream: {reason}"
                        )
                if indicator.absorb(message):
                    continue
                # The resolved switch travels with the message: the indicator
                # owns collapsed reasoning, so the print path must not re-derive
                # the setting from this session when a caller overrode it (a
                # sub-agent run, ``prompt_async(show_thinking_stream=...)``).
                await print_agent_json(
                    message,
                    session,
                    output_function,
                    format_output=format_output,
                    show_thinking_stream=effective_show_thinking_stream,
                )
        except LoopDetectedError as exc:
            indicator.finish()
            base._stream.colorful_print_word(
                f"Loop detected ({exc}); discarded repeated output.",
                fg=Color.BRIGHT_YELLOW,
                styles=[Style.BOLD],
                require_new_line=True,
            )
            with contextlib.suppress(Exception):
                session._loop_stopped = True
            raise
        finally:
            indicator.finish()

    for attempt in range(max_retries):
        if session._cancel_event is not None and session._cancel_event.is_set():
            return  # caller treats normal return as success; cancel handled by caller
        try:
            start_time = time.time()
            base._stream._last_char_was_newline = True

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Prompt timed out")
                await asyncio.wait_for(_run_prompt_iter(), timeout=remaining)
            else:
                await _run_prompt_iter()

            # flush output
            if format_output:
                print_agent_json_flush_text()
                if not base._stream._last_char_was_newline:
                    base._stream.print_word("\n", require_new_line=True)
            else:
                base._stream.print_word("\n", require_new_line=True)
            if info_print:
                end_time = time.time()
                _print_usage(session, end_time - start_time)
            return  # success
        except KeyboardInterrupt:
            if session:
                session.cancel()
            raise
        except (RunCancelled, LoopDetectedError):
            # Cancellation (user interrupt, ``interrupt_agent`` closing the
            # session) or a provider infinite repetition loop is never a
            # transient failure. Retrying here used to re-enter
            # ``session.prompt()`` on the already-closed session, which raised
            # ``SessionStateError("Session is closed")`` twice more (with a
            # 1 s sleep between) and surfaced a confusing doubled
            # "Session is closed" + "prompt failed." spam.  Propagate as-is.
            raise
        except BudgetExceededError:
            # The task token budget is a *task* limit: the hard stop already
            # wrote its checkpoint and ended the turn.  Re-sending the same
            # prompt here started a fresh turn (with a fresh budget baseline)
            # and let one runaway task spend several times its allowance
            # (kimix_defection.md K-4).  Never retry it.
            raise
        except (asyncio.TimeoutError, TimeoutError) as te:
            base._stream.colorful_print_word(
                f"Prompt timed out: {te}",
                fg=Color.BRIGHT_RED, styles=[Style.BOLD], require_new_line=True,
            )
            if session:
                session.cancel()
            raise
        except Exception as e:
            if getattr(session, "_closed", False):
                # The session was closed mid-turn (e.g. ``interrupt_agent``):
                # no retry can ever succeed on a closed session, so raise
                # immediately instead of printing/sleeping/re-spamming.
                raise
            base._stream.colorful_print_word(str(e), fg=Color.BRIGHT_RED, styles=[Style.BOLD], require_new_line=True)
            if session:
                session.cancel()
            # HTTP API errors are already retried at the low-level chat-provider/soul
            # layer; do not add another retry loop here.
            if isinstance(e, APIStatusError):
                raise
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(1)


async def _run_single_prompt(
    session: Session,
    prompt_str: str,
    output_function: Callable[[str, MessageType], Any] | None,
    cancel_callable: Callable[[], bool] | None,
    merge_wire_messages: bool,
    info_print: bool,
    label: str = "Start...",
    format_output: bool = False,
    timeout: float | None = None,
    show_thinking_stream: bool | None = None,
) -> bool:
    """Send a single prompt with retries and backup-provider failover.

    Tries the current (active) provider first with up to ``max_retries``
    attempts. If all attempts fail, iterates through ``sub_providers`` with
    ``role == "backup"`` (in declaration order), switching the session's
    LLM to each backup provider and retrying. Once a backup succeeds, the
    session **stays** on that provider for subsequent prompts.

    ``show_thinking_stream`` is forwarded verbatim to every attempt (including
    the backup-provider ones), so one prompt invocation prints reasoning
    consistently.

    Returns True on success, False on cancellation. In the interactive CLI,
    KeyboardInterrupt propagates to the dispatcher and stops queued prompts.
    Raises on unrecoverable failure (all providers exhausted).
    """
    if info_print:
        base._stream.colorful_print_word(f"{label}\n", fg=base.Color.BRIGHT_CYAN, require_new_line=True)

    # A new prompt invocation starts a fresh failover budget: accounts that
    # failed during the *previous* turn may be healthy again, so never let them
    # stay excluded for the rest of the process.
    _reset_tried_api_keys(session)

    # Compute the overall deadline (shared across primary + backups)
    deadline: float | None = None
    if timeout is not None:
        deadline = time.monotonic() + timeout

    # ── Phase A: Try the current (active) provider ──
    primary_exc: Exception | None = None
    try:
        await _run_prompt_attempts(
            session, prompt_str, output_function, cancel_callable,
            merge_wire_messages, info_print, format_output, deadline, label,
            show_thinking_stream=show_thinking_stream,
        )
        return True  # success on active provider
    except KeyboardInterrupt:
        if _cli_exit_on_interrupt.get():
            raise
        return False
    except RunCancelled:
        # Cancelled mid-turn (interrupt_agent / user cancel): not a failure,
        # so no backup-provider failover - mirror the KeyboardInterrupt path.
        return False
    except BudgetExceededError:
        # Task budget exhausted: deterministic outcome, not a provider failure —
        # failover would just start a fresh turn against another account.
        raise
    except LoopDetectedError as exc:
        # In-soul nudge recovery was already exhausted. A decoding loop is a
        # model/provider bug, so fail over to a *different* backup model if
        # one is configured (same-URL account rotation rarely changes the
        # model weights and is skipped below).
        primary_exc = exc
    except (asyncio.TimeoutError, TimeoutError) as te:
        # Timeout: if a deadline was set and we still have time, backups
        # may help; if the overall deadline passed, propagate.
        if deadline is not None and (deadline - time.monotonic()) <= 0:
            raise
        primary_exc = te
        # Fall through to backup providers
    except Exception as exc:
        # Active provider failed — fall through to another account / backup provider
        primary_exc = exc

    # ── Phase A2: Another api key on the SAME endpoint ──
    # The account behind this URL exhausted its retries (HTTP error, quota or a
    # dead connection).  Another account of the same URL keeps the model, the
    # context window and the tool schemas identical, so it is a far cheaper
    # failover than switching to a different ``backup`` provider — try it first.
    while (
        not isinstance(primary_exc, LoopDetectedError)
        and await _rotate_api_key_after_failure(session, primary_exc)
    ):
        try:
            await _run_prompt_attempts(
                session, prompt_str, output_function, cancel_callable,
                merge_wire_messages, info_print, format_output, deadline, label,
                show_thinking_stream=show_thinking_stream,
            )
            return True  # new account works — the session stays on it
        except KeyboardInterrupt:
            if _cli_exit_on_interrupt.get():
                raise
            return False
        except RunCancelled:
            return False
        except BudgetExceededError:
            raise
        except LoopDetectedError as exc:
            primary_exc = exc
            break
        except (asyncio.TimeoutError, TimeoutError) as te:
            primary_exc = te
            if deadline is not None and (deadline - time.monotonic()) <= 0:
                raise
        except Exception as exc:
            primary_exc = exc

    # ── Phase B: Try backup providers ──
    from kimix.utils.config import get_backup_providers

    backups = get_backup_providers()
    if not backups:
        if isinstance(primary_exc, LoopDetectedError):
            with contextlib.suppress(Exception):
                session._loop_stopped = True
            base._stream.colorful_print_word(
                format_loop_fallback_text(prompt_str),
                fg=Color.BRIGHT_YELLOW,
                styles=[Style.BOLD],
                require_new_line=True,
            )
            return False
        # No backups configured — propagate the primary failure.
        if primary_exc is not None:
            raise primary_exc
        return False

    active_key = _provider_key(_get_active_provider_dict(session) or {})
    last_error: Exception | None = None

    for backup in backups:
        # Skip the currently active provider (already tried)
        if _provider_key(backup) == active_key:
            continue
        if session._cancel_event is not None and session._cancel_event.is_set():
            return False

        # Switch the session's LLM to this backup provider and resume
        switched = await _switch_session_provider(session, backup)
        if not switched:
            continue

        # Print a notice about the switch
        model_name = backup.get("model", "unknown")
        base._stream.colorful_print_word(
            f"Switching to backup provider: {model_name}\n",
            fg=Color.BRIGHT_YELLOW, styles=[Style.BOLD], require_new_line=True,
        )

        # Update the active key so we don't re-try this backup
        active_key = _provider_key(backup)

        try:
            await _run_prompt_attempts(
                session, prompt_str, output_function, cancel_callable,
                merge_wire_messages, info_print, format_output, deadline,
                label=f"Backup ({model_name})...",
                show_thinking_stream=show_thinking_stream,
            )
            return True  # backup succeeded — session stays on this provider
        except KeyboardInterrupt:
            if _cli_exit_on_interrupt.get():
                raise
            return False
        except RunCancelled:
            return False
        except LoopDetectedError as exc:
            last_error = exc
            continue  # this backup also looped — try the next backup model
        except (asyncio.TimeoutError, TimeoutError) as te:
            last_error = te
            # This backup timed out — try the next backup if deadline allows
            if deadline is not None and (deadline - time.monotonic()) <= 0:
                break  # no time left
            continue
        except Exception as exc:
            last_error = exc
            continue  # try next backup

    # ── All providers exhausted ──
    if isinstance(last_error or primary_exc, LoopDetectedError):
        with contextlib.suppress(Exception):
            session._loop_stopped = True
        base._stream.colorful_print_word(
            format_loop_fallback_text(prompt_str),
            fg=Color.BRIGHT_YELLOW,
            styles=[Style.BOLD],
            require_new_line=True,
        )
        return False
    if last_error is not None:
        raise last_error
    if primary_exc is not None:
        raise primary_exc
    return False
def prepare_prompt_text(prompt_str: str, *, sanitize: bool = True) -> str:
    """The text actually sent for a user prompt.

    Prompts are delivered verbatim: with ``sanitize=True`` only tokenizer-hostile
    characters are dropped (lone surrogates, Unicode noncharacters, invisible
    padding, C0/C1 controls) — paths are never wrapped in backticks, and no
    Unicode normalization, case folding or whitespace/punctuation collapse is
    applied.  ``sanitize=False`` returns the exact trimmed text.
    """
    text = prompt_str.strip()
    if not sanitize:
        return text
    from kimix.utils.prompt_str import escape_file_paths
    return escape_file_paths(text)


async def prompt_async(
    prompt_str: str,
    session: Session | None = None,
    # settings
    output_function: Callable[[str, MessageType], Any] | None = None,
    info_print: bool = True,
    cancel_callable: Callable[[], bool] | None = None,
    close_session_after_prompt: bool = False,
    merge_wire_messages: bool | None = None,
    ensure_todo_finished: bool = True,
    export_todo_list_path: Path | None = None,
    format_output: bool = False,
    timeout: float | None = None,
    sanitize: bool = True,
    show_thinking_stream: bool | None = None,
    *,
    goal: bool = False,
) -> None:
    """Send *prompt_str* to *session* and print the turn to the CLI.

    ``goal=True`` enables verification and todo follow-ups for this prompt
    only, including its retries. Regular prompts end when the model stops.

    ``show_thinking_stream`` decides whether this prompt prints the model's
    reasoning content to the CLI: True streams the raw thinking text, False
    collapses it to a compact ``thinking...`` liveness indicator (the default
    in the ``Config`` schema), and None — the default — resolves the value from
    *session* (live ``Config`` → ``custom_config`` → schema default).  It is a
    display-only switch: ``output_function`` still receives every reasoning
    chunk either way, and a caller driving another agent's session can pass the
    owning agent's setting so both print identically.
    """

    if export_todo_list_path is not None and export_todo_list_path.suffix.lower() != ".json":
        base.print_error(
            f"Invalid todo list export path: {export_todo_list_path}. "
            "Path must end with .json"
        )
        export_todo_list_path = None

    if session is None:
        session = await _create_default_session_async()
        close_session_after_prompt = False
    prompt_str = prepare_prompt_text(prompt_str, sanitize=sanitize)
    if merge_wire_messages is None:
        merge_wire_messages = output_function is not None

    # Store the (possibly transformed) prompt_str on the runtime so that
    # todo tool and _maybe_build_todo_reminder can inject it into their
    # ALL_DONE_REMINDER / reminder messages.
    cli = getattr(session, "_cli", None)
    if cli is not None:
        runtime = getattr(cli, "_runtime", None)
        if runtime is not None:
            runtime.current_prompt = prompt_str

    # A prompt that stopped because its session was closed (``interrupt_agent``,
    # a parent-close cascade, CLI shutdown) is a *cancellation* of a
    # conversation that no longer exists, not a prompt that failed: reporting it
    # as one produced the confusing "Prompt error (gracefully handled): Session
    # is closed" + "prompt failed." pair, which looks like an agent failure
    # while the agent has simply been torn down.  Set below and honoured by the
    # final branch, so nothing is printed for it.
    cancelled_by_close = False
    goal_token = cli_goal_mode.set(goal)
    try:
        if ensure_todo_finished:
            # When ensure_todo_finished=True, catch ALL exceptions from the
            # main prompt so the caller never sees an unhandled exception.
            # Errors are logged, and the todo-reminder loop still runs to
            # salvage any unfinished items before graceful return.
            try:
                prompt_success = await _run_single_prompt(
                    session,
                    prompt_str,
                    output_function,
                    cancel_callable,
                    merge_wire_messages,
                    info_print,
                    label="Start...",
                    format_output=format_output,
                    timeout=timeout,
                    show_thinking_stream=show_thinking_stream,
                )
            except Exception as exc:
                if _session_closed(session):
                    cancelled_by_close = True
                    prompt_success = False
                else:
                    base._stream.colorful_print_word(
                        f"Prompt error (gracefully handled): {exc}",
                        fg=Color.BRIGHT_RED,
                        styles=[Style.BOLD],
                        require_new_line=True,
                    )
                    prompt_success = False
        else:
            prompt_success = await _run_single_prompt(
                session,
                prompt_str,
                output_function,
                cancel_callable,
                merge_wire_messages,
                info_print,
                label="Start...",
                format_output=format_output,
                timeout=timeout,
                show_thinking_stream=show_thinking_stream,
            )
        if prompt_success and ensure_todo_finished:
            closing_rounds = _get_cli_closing_reminder_rounds(session)
            max_todo_attempts = closing_rounds
            for attempt in range(max_todo_attempts):
                todo_reminder = await _maybe_build_todo_reminder(session, strong=(attempt > 0))
                if todo_reminder is None:
                    break
                label = "Todo review..." if attempt == 0 else "Final todo review..."
                try:
                    await _run_single_prompt(
                        session,
                        todo_reminder,
                        output_function,
                        cancel_callable,
                        merge_wire_messages,
                        info_print,
                        label=label,
                        format_output=True,
                        show_thinking_stream=show_thinking_stream,
                    )
                except Exception as reminder_exc:
                    base._stream.colorful_print_word(
                        f"Todo reminder failed: {reminder_exc}",
                        fg=Color.BRIGHT_RED,
                        styles=[Style.BOLD],
                        require_new_line=True,
                    )
                    break
        elif (
            not prompt_success
            and not cancelled_by_close
            and not getattr(session, "loop_stopped", False)
            and not getattr(session, "_loop_stopped", False)
        ):
            base._stream.colorful_print_word("prompt failed.", fg=Color.BRIGHT_RED, styles=[Style.BOLD], require_new_line=True)

    finally:
        cli_goal_mode.reset(goal_token)
        try:
            if session:
                if export_todo_list_path is not None:
                    try:
                        await _export_session_todos(session, export_todo_list_path)
                    except Exception as exc:
                        base.print_error(f"Failed to export todos: {exc}")
                try:
                    await _clear_session_todos(session)
                except Exception as exc:
                    base.print_error(f"Failed to clear todos: {exc}")
                if close_session_after_prompt:
                    try:
                        await close_session_async(session)
                    except Exception as exc:
                        base.print_error(f"Failed to close session: {exc}")
        except Exception:
            # Absolute last resort: never let cleanup exceptions escape
            pass
        base._stream.print_word("", True)


def prompt(
    prompt_str: str,
    session: Session | None = None,
    # settings
    output_function: Callable[[str, MessageType], Any] | None = None,
    info_print: bool = True,
    cancel_callable: Callable[[], bool] | None = None,
    close_session_after_prompt: bool = False,
    merge_wire_messages: bool | None = None,
    ensure_todo_finished: bool = True,
    export_todo_list_path: Path | None = None,
    format_output: bool = False,
    timeout: float | None = None,
    sanitize: bool = True,
    show_thinking_stream: bool | None = None,
    *,
    goal: bool = False,
) -> None:
    """Synchronous :func:`prompt_async`.

    ``show_thinking_stream`` decides whether the model's reasoning content is
    printed to the CLI (True: raw stream, False: collapsed ``thinking...``
    indicator, None: resolved from *session*).  It is forwarded to every turn
    this call runs, including the todo-review reminders.
    """
    # Run on the process event loop instead of a throw-away ``asyncio.run`` loop:
    # the session keeps living across conversations, so closing the loop after
    # each one left its loop-bound state dangling and the *next* conversation
    # failed with ``RuntimeError: Event loop is closed``.
    run_on_event_loop(
        prompt_async(
            prompt_str,
            session,
            # settings
            output_function,
            info_print,
            cancel_callable,
            close_session_after_prompt,
            merge_wire_messages=merge_wire_messages,
            ensure_todo_finished=ensure_todo_finished,
            export_todo_list_path=export_todo_list_path,
            format_output=format_output,
            timeout=timeout,
            sanitize=sanitize,
            show_thinking_stream=show_thinking_stream,
            goal=goal,
        ))


def prompt_path(
    path: Path,
    split_word: Optional[str] = None,
    session: Session | None = None,
    after_prompt_coro: Any = None,
    show_thinking_stream: bool | None = None,
) -> None:
    """Prompt with the contents of *path*, forwarding ``show_thinking_stream``."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            s = f.read()
    except Exception:
        base._stream.colorful_print_word(f'File {str(path)} not found.', fg=Color.BRIGHT_RED, styles=[Style.BOLD], require_new_line=True)
    coro = None
    if after_prompt_coro is not None:
        coro = after_prompt_coro()
    if split_word:
        words = s.strip().split(split_word)
        for i in words:
            prompt(i, session=session, show_thinking_stream=show_thinking_stream)
            if coro is not None:
                try:
                    next(coro)
                except StopIteration:
                    coro = None
    else:
        prompt(s, session=session, show_thinking_stream=show_thinking_stream)
        if coro is not None:
            try:
                next(coro)
            except StopIteration:
                coro = None


def build_planner_provider_dict() -> dict[str, Any]:
    """Build the provider_dict for a short-lived planner session.

    Falls back to the main provider settings when no ``planner`` sub-provider
    is configured. Deep-copies before returning so the shared default provider
    dicts are never mutated. Shared by ``prompt_plan_async`` and both server
    session managers so the planner creation sites cannot drift apart.
    """
    import copy

    planner_provider = base.get_default_sub_provider("planner")
    if planner_provider is None or not planner_provider.get("type"):
        # No usable planner sub-provider configured (e.g. the config has
        # no `sub_providers` key): fall back to the main provider settings
        # so the planner session can still be created.
        planner_provider = base._default_provider
    # Deep-copy so we don't mutate the shared default provider dict
    planner_provider = copy.deepcopy(planner_provider) if planner_provider else {}
    return planner_provider


def lock_planner_session_read_only(session: Session) -> None:
    """Mark a planner session read-only so it receives no auto-injections.

    ``KimiSoul`` skips notification delivery (``deliver_pending("llm")``)
    for read-only runtimes, so pending notifications are never appended to the
    plan session's context as fake user requests.
    """
    cli = getattr(session, "_cli", None)
    if cli is None:
        return
    runtime = getattr(cli, "_runtime", None)
    if runtime is not None:
        runtime.read_only = True


async def _ask_user(question: str) -> str | None:
    """Ask *question* through the CLI's keyboard-input funnel (``_input``).

    ``kimix.cli_impl.utils._input`` is the CLI's single stdin entry point: the
    interactive CLI keeps a daemon thread blocked in ``input()`` for the whole
    process lifetime (``CLIIPCServer.read_input`` starts ``kimix-local-input``)
    and that thread consumes every typed line. Reading through it — instead of
    a second, independent ``input()`` — pops the very same queue (terminal
    *and* ``kimix connect`` input), so the answer actually arrives. Outside the
    CLI (embedded use, tests) ``_input`` falls back to ``input()``.

    ``None`` means the answer can never arrive (EOF or an embedded caller's
    interrupt). CLI interrupts propagate to the dispatcher. The question goes through
    the same stream as every other CLI prompt (and is flushed before blocking),
    so it is always visible before the terminal waits for input.

    The read runs on a private **daemon** thread
    (:func:`kimix.utils.event_loop.run_in_daemon_thread`), never on
    ``asyncio.to_thread``.  A confirmation prompt blocks for as long as the user
    stares at it, and the process-lifetime event loop's default executor is a
    :class:`ThreadPoolExecutor` whose workers ``concurrent.futures.thread``
    joins during interpreter shutdown.  Pressing Ctrl+C at the question
    cancels *this* coroutine but not the worker parked in ``input()``, so the
    process printed ``bye.`` and then hung forever in that join (and the next
    Ctrl+C raised inside ``t.join()``: "Exception ignored on threading
    shutdown").  A daemon thread is never joined, so the interrupt only costs a
    parked thread that dies with the process.
    """
    from kimix.cli_impl.utils import _input

    base._stream.colorful_print_word(
        f"{question}\n",
        fg=Color.BRIGHT_YELLOW,
        styles=[Style.BOLD],
        require_new_line=True,
        flush=True,
    )
    try:
        return await run_in_daemon_thread(_input)
    except (EOFError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt) and _cli_exit_on_interrupt.get():
            raise
        base._stream.colorful_print_word(
            "\nNo answer received, plan mode ended without implementing the plan.\n",
            fg=Color.BRIGHT_RED,
            styles=[Style.BOLD],
            require_new_line=True,
            flush=True,
        )
        return None


def _planner_display_session(planner_session: Session) -> Any:
    """The session whose ``show_thinking_stream`` a planner turn must follow.

    Plan mode runs in its own short-lived session created from
    :func:`build_planner_provider_dict`, i.e. from *provider* settings only: its
    ``Config`` is a fresh schema default and says nothing about the user's
    reasoning-display preference.  The planner prints on the console of the
    session that spawned it, so that session's live config is the source of
    truth — the same rule the ``subagent`` tool applies when it forwards
    ``_parent_show_thinking_stream`` to a child run.

    Falls back to the planner session itself for embedded use (no default
    session), where :func:`_resolve_show_thinking_stream` then reads whatever
    that session carries and finally the schema default.
    """
    try:
        from kimix.utils import _globals as _session_globals

        owner = _session_globals._default_session
    except Exception:
        owner = None
    return owner if owner is not None else planner_session


async def _run_planner_turn(
    planner_session: Session,
    prompt_text: str,
    *,
    display_session: Any = None,
    show_thinking_stream: bool | None = None,
) -> None:
    """Stream one planner turn, honouring the reasoning-display setting.

    Plan mode used to hand every wire message straight to
    :func:`print_agent_json`, so a planner dumped its raw reasoning even with
    ``show_thinking_stream = false`` — the collapsed ``thinking...`` indicator
    of the regular prompt loop was simply never involved.  This mirrors
    :func:`_run_prompt_attempts` for the planner's own stream: reasoning is
    absorbed by :class:`_ThinkingIndicator` when streaming is off, everything
    else is rendered as before, and the open block is always closed (token
    summary printed) even when the turn dies mid-stream.
    """
    owner = display_session if display_session is not None else planner_session
    effective_show_thinking_stream = _resolve_show_thinking_stream(
        owner, override=show_thinking_stream
    )
    indicator = _ThinkingIndicator(
        planner_session,
        None,
        enabled=not effective_show_thinking_stream,
        format_output=True,
    )
    try:
        async for message in planner_session.prompt(prompt_text):
            if indicator.absorb(message):
                continue
            # Resolved from the *owner* session above: the planner's own fresh
            # config says nothing about the user's reasoning-display preference.
            await print_agent_json(
                message,
                planner_session,
                None,
                True,
                show_thinking_stream=effective_show_thinking_stream,
            )
    finally:
        indicator.finish()
        # The planner stream is rendered with ``format_output=True``, which
        # buffers assistant text until a non-text message arrives.  Close the
        # turn like the regular prompt loop does, so a plan whose last step is
        # prose is not left unprinted in the buffer.  Rendering must never mask
        # the error that ended a failed turn, hence the guard.
        try:
            print_agent_json_flush_text()
        except Exception:
            pass


async def prompt_plan_async(
    requirement: str,
    plan_file: str | Path = "plan.md",
    *,
    show_thinking_stream: bool | None = None,
    resume_session_id: str | None = None,
) -> None:
    """Run plan mode: generate a plan, review it, then implement it.

    ``show_thinking_stream`` decides whether the *planner* session's reasoning
    content is printed to the CLI, exactly like :func:`prompt_async` for a
    regular turn: True streams the raw thinking text, False collapses it to the
    compact ``thinking...`` liveness indicator, and None — the default —
    resolves the value from the session that spawned the planner (live
    ``Config`` → ``custom_config`` → schema default).  A planner session is
    created fresh for every run, so without that indirection its own config
    would always answer with the schema default and plan mode would ignore the
    user's setting.

    ``resume_session_id`` resumes an interrupted ``/plan`` run: the saved
    planner session is reopened (when present), an existing non-empty plan
    file is kept (skipping re-generation) and the flow continues at the review
    step. The resume checkpoint (planner session id + plan file path +
    requirement + stage) is persisted in the calling session's state so
    ``/plan:resume`` can pick up after a crash or Ctrl+C.
    """
    import kimi_cli.tools.note as note

    plan_file = Path(plan_file)
    resuming = bool(resume_session_id)
    try:
        from kimix.utils import _globals as _plan_globals

        owner_session = _plan_globals._default_session
    except Exception:
        owner_session = None

    def _save_resume(**fields: Any) -> None:
        try:
            from kimi_cli.soul.task_plan import save_plan_resume_state

            if owner_session is not None:
                save_plan_resume_state(owner_session, **fields)
        except Exception:
            pass

    def _clear_resume() -> None:
        try:
            from kimi_cli.soul.task_plan import clear_plan_resume_state

            if owner_session is not None:
                clear_plan_resume_state(owner_session)
        except Exception:
            pass

    if not resuming:
        if plan_file.is_file():
            plan_file.unlink()
        _save_resume(
            plan_file=str(plan_file),
            requirement=requirement,
            stage="planning",
            plan_session_id=None,
        )

    note._enable_plan = True
    planner_session: Session | None = None
    completed_cleanly = False

    try:
        planner_provider = build_planner_provider_dict()
        # Inherit the caller's working directory so relative plan paths and
        # AGENTS.md/skills resolution match the session that spawned the planner
        # (a planner session that defaults to the process CWD cannot find the
        # repo files the caller references).
        planner_work_dir = None
        try:
            from kimix.utils import _globals as _session_globals

            default = _session_globals._default_session
            if default is not None:
                raw = getattr(default, "work_dir", None)
                if raw is None:
                    cli = getattr(default, "_cli", None)
                    cli_session = getattr(cli, "session", None) if cli is not None else None
                    raw = getattr(cli_session, "work_dir", None)
                if raw is not None:
                    planner_work_dir = raw if isinstance(raw, KaosPath) else KaosPath(str(raw))
        except Exception:
            planner_work_dir = None
        planner_session = None
        if resuming:
            try:
                planner_session = await _create_session_async(
                    session_id=resume_session_id,
                    agent_type=SystemPromptType.TodoMaker,
                    agent_file='agent_planner.json',
                    provider_dict=planner_provider,
                    work_dir=planner_work_dir,
                    resume=True,
                )
            except Exception:
                planner_session = None
        if planner_session is None:
            planner_session = await _create_session_async(
                agent_type=SystemPromptType.TodoMaker,
                agent_file='agent_planner.json',
                provider_dict=planner_provider,
                work_dir=planner_work_dir,
            )
        planner_session.get_custom_data()["plan_writing_path"] = plan_file
        _save_resume(
            plan_session_id=getattr(planner_session, "id", None),
            plan_file=str(plan_file),
            requirement=requirement,
            stage="planning",
        )

        # Reasoning display is a preference of the session that owns the
        # terminal; the planner is a fresh session, so resolve it from its
        # owner instead of from the planner's own schema-default config.
        planner_display_session = _planner_display_session(planner_session)

        # Lock the planner session to read-only so it cannot write to the filesystem
        # or modify external state — its sole job is to generate a plan via write_plan.
        # This also blocks notification delivery into the plan session.
        lock_planner_session_read_only(planner_session)

        reminder = (
            "read the following requirement carefully and generate a comprehensive plan. "
            "save the complete plan to a file using the write_plan tool. "
            f"Requirement:\n{requirement.strip()}"
        )

        # Single attempt, never re-prompt: re-sending the requirement (or any
        # machine-phrased nudge) as a fresh user-role turn makes planners
        # misread it as the user echoing/confirming the original request
        # ("The user is echoing the original requirement. The plan is already
        # saved."), producing hallucinated confirmation turns. If the single
        # turn does not produce a plan file, report the failure instead.
        #
        # The plan file is checked on EVERY exit path, not just the clean one:
        # the turn can die mid-stream AFTER write_plan already succeeded
        # (e.g. a transient provider error on the closing summary step). That
        # plan is complete and valid — salvage it instead of failing the run.
        plan_generated = plan_file.exists() and plan_file.stat().st_size > 0
        if resuming and plan_generated:
            base._stream.colorful_print_word(
                f"Resuming plan session — existing plan file: {plan_file.absolute()}\n",
                fg=Color.BRIGHT_CYAN,
                require_new_line=True,
            )
        else:
            try:
                base._stream.colorful_print_word(
                    "Generating plan...\n",
                    fg=Color.BRIGHT_CYAN,
                    require_new_line=True,
                )
                await _run_planner_turn(
                    planner_session,
                    reminder,
                    display_session=planner_display_session,
                    show_thinking_stream=show_thinking_stream,
                )
                base._stream.print_word("\n", require_new_line=True)
            except KeyboardInterrupt:
                if planner_session:
                    planner_session.cancel()
                if _cli_exit_on_interrupt.get():
                    raise
            except Exception:
                if planner_session:
                    planner_session.cancel()
                # No plan on disk -> the generation truly failed; surface the error.
                if not plan_file.exists() or plan_file.stat().st_size == 0:
                    raise
            plan_generated = plan_file.exists() and plan_file.stat().st_size > 0
        if not plan_generated:
            base._stream.colorful_print_word(
                "Plan generation failed: plan file not found.",
                fg=Color.BRIGHT_RED,
                styles=[Style.BOLD],
                require_new_line=True,
            )
            return
        _save_resume(
            plan_session_id=getattr(planner_session, "id", None),
            plan_file=str(plan_file),
            requirement=requirement,
            stage="review",
        )

        def _open_plan_file(filepath: Path) -> None:
            """Open the plan file with the system default application."""
            try:
                if sys.platform == "win32":
                    os.startfile(str(filepath))
                elif sys.platform == "darwin":
                    subprocess.run(["open", str(filepath)])
                else:
                    subprocess.run(["xdg-open", str(filepath)])
            except Exception:
                pass

        base._stream.colorful_print_word(
            f"Plan generated: {plan_file.absolute()}\n",
            fg=Color.BRIGHT_GREEN,
            styles=[Style.BOLD],
            require_new_line=True,
        )
        _open_plan_file(plan_file)

        # Review loop: let the user approve or request revisions.
        #
        # Both questions are asked through ``_ask_user`` (the CLI's input
        # reader), never through a bare ``input()``: the CLI already owns the
        # terminal with its own reader thread, so a second ``input()`` would
        # never see the typed answer — the question stayed on screen and the
        # flow hung until the user gave up.
        execute_plan = True
        while True:
            user_input = await _ask_user("Do you want to implement the plan? (y/n): ")
            if user_input is None:
                execute_plan = False
                break
            if user_input.strip().lower() == "y":
                break

            # User wants to revise the plan — get feedback and loop back to planner
            feedback = await _ask_user(
                "Please describe the changes you want (/quit to give up): "
            )
            if feedback is None:
                execute_plan = False
                break
            feedback = feedback.strip()
            if not feedback:
                continue
            if feedback.lower() == '/quit':
                execute_plan = False
                break
            revision_reminder = (
                "The user reviewed the plan and wants the following changes:\n\n"
                f"{feedback.strip()}\n\n"
                "Please update the plan file accordingly using the write_plan or edit_plan tools. "
            )
            try:
                base._stream.colorful_print_word(
                    "Revising plan...\n",
                    fg=Color.BRIGHT_CYAN,
                    require_new_line=True,
                )
                await _run_planner_turn(
                    planner_session,
                    revision_reminder,
                    display_session=planner_display_session,
                    show_thinking_stream=show_thinking_stream,
                )
                base._stream.print_word("\n", require_new_line=True)

                # Re-open the updated plan file for review
                if plan_file.exists():
                    _open_plan_file(plan_file)
            except KeyboardInterrupt:
                if planner_session:
                    planner_session.cancel()
                if _cli_exit_on_interrupt.get():
                    raise
                return
            except Exception as exc:
                base._stream.colorful_print_word(
                    f"Revision failed: {exc}",
                    fg=Color.BRIGHT_RED,
                    styles=[Style.BOLD],
                    require_new_line=True,
                )
                # Continue the loop so the user can try again

        note._enable_plan = False
        if not execute_plan:
            return

        if not plan_file.exists():
            base._stream.colorful_print_word(
                f"Plan file {plan_file} no longer exists. Aborting.",
                fg=Color.BRIGHT_RED,
                styles=[Style.BOLD],
                require_new_line=True,
            )
            return

        plan_content = plan_file.read_text(encoding="utf-8", errors="replace")
        plan_size = len(plan_content.encode("utf-8"))
        _save_resume(
            plan_session_id=getattr(planner_session, "id", None),
            plan_file=str(plan_file),
            requirement=requirement,
            stage="implementing",
        )
        regular_session = await _create_default_session_async()
        if plan_size > 100 * 1024:
            impl_prompt = f"Read this plan `{plan_file}`, carefully research, read all related files first, call todo_list to record, then implement the plan step-by-step."
        else:
            impl_prompt = f"Read this plan:\n\n{plan_content}\n\ncarefully research, read all related files first, call todo_list to record, then implement the plan step-by-step:"
        await prompt_async(
            impl_prompt,
            session=regular_session,
            ensure_todo_finished=False,
            format_output=True
        )
        completed_cleanly = True
    except Exception as exc:
        base._stream.colorful_print_word(
            f"prompt_plan failed: {exc}",
            fg=Color.BRIGHT_RED,
            styles=[Style.BOLD],
            require_new_line=True,
        )
    finally:
        note._enable_plan = False
        if planner_session:
            await close_session_async(planner_session)
        if completed_cleanly:
            _clear_resume()


def prompt_plan(
    requirement: str,
    plan_file: str | Path = "plan.md",
    *,
    show_thinking_stream: bool | None = None,
    resume_session_id: str | None = None,
) -> None:
    """Synchronous :func:`prompt_plan_async`.

    ``show_thinking_stream`` is forwarded verbatim, so an embedding caller can
    pin the planner's reasoning display instead of letting it resolve from the
    session that spawned the planner (the usual case).
    ``resume_session_id`` resumes an interrupted plan run (see
    :func:`prompt_plan_async`).
    """
    # Same event loop as ``prompt``: the planner session is prompted repeatedly
    # (plan generation, revisions, implementation) and must keep its loop-bound
    # state across those conversations.
    kwargs: dict[str, Any] = {"show_thinking_stream": show_thinking_stream}
    if resume_session_id is not None:
        kwargs["resume_session_id"] = resume_session_id
    run_on_event_loop(prompt_plan_async(requirement, plan_file, **kwargs))
