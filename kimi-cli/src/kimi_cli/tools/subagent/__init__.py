from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import orjson
from pydantic import AliasChoices, BaseModel, Field, field_validator

from kaos.path import KaosPath
from kimi_cli.config import Config
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.common import _create_script_file, _display_temp_path
from kimi_cli.tools.file.output_utils import fold_text_preview
from kimi_cli.utils.io import atomic_write_text
from kimi_cli.tools.prompt_common import accepts_alias_text

# NOTE: ``kimi_cli`` must not import ``kimix``/``kimi_agent_sdk`` at module load
# (``kimix`` depends on ``kimi_cli``, and the SDK imports ``kimi_cli.app``, which
# would form a cycle).  All ``kimix.*`` symbols (``base``, ``utils``,
# ``MessageType``, ``SystemPromptType``, ``_create_session_async``,
# ``close_session_async``, ``_session_globals``, ``register_session_close_hook``)
# and the ``kimi_agent_sdk`` ``Session`` / ``_sdk_sessions_dir`` helpers are
# imported lazily inside the functions that use them.  ``SdkSession`` appears
# only in (string) annotations under ``from __future__ import annotations``.
from kosong.tooling import CallableTool2, Tool, ToolError, ToolOk, ToolReturnValue

from .store import AgentSessionEntry, AgentSessionStore, ConversationTurn

# Module-level registry mapping sub-agent session id -> its store entry.
_agent_entries: dict[str, AgentSessionEntry] = {}

# Guards every module-global registry below.  Sessions may live on separate
# worker threads/event loops (the server starts one thread per session), so
# a plain dict without a lock is not enough for compound operations such as
# claim check-then-set, child-registry pop loops, and close cascades.  Short
# synchronous critical sections only: never hold this across an await.
_REGISTRY_LOCK = threading.RLock()

# Sub-agent session id -> token of the run currently driving that session.
#
# One sub-agent session can only be prompted by one run at a time: the SDK
# raises ``SessionStateError("Session is already running")`` for a second
# concurrent prompt, and ``prompt_async`` reacts to *any* prompt exception by
# cancelling that session — which would abort the sibling run and, because the
# finishing run closes the session, leave the other with the opaque
# ``SessionStateError("Session is closed")``.  A claim is taken when the run is
# prepared (before any prompt starts) and released when it finishes, so a
# parallel dispatch through several concurrent ``subagent`` tool calls that
# targets one session id twice fails fast with a clear message instead of
# corrupting both runs.  Claims can arrive from concurrent tool calls on one
# loop or from different sessions on separate worker threads, so the
# check-then-set runs under ``_REGISTRY_LOCK``.
_active_runs: dict[str, object] = {}

# Active sub-agent *name* reservations: (parent session scope, name) -> token.
#
# A sub-agent name is unique among the sub-agents that are currently working
# under one main agent session.  The reservation is taken before the session is
# created (so two racing calls with the same name cannot both materialize a
# session) and released as soon as the run finishes, making the name available
# to later sub-agents.  Names in different main sessions are independent.
_active_names: dict[tuple[str, str], object] = {}

# Separator used to namespace module-global registry keys by parent session so
# two main sessions may run sub-agents with the same name concurrently without
# clobbering each other's registrations.
_SCOPE_SEP = "\x1f"


def _scoped_key(scope: str, value: str) -> str:
    return f"{scope}{_SCOPE_SEP}{value}" if scope else value


def _parent_scope(session: Any) -> str:
    """Stable per-parent-session key used to scope name/run registrations."""
    parent_id = _cli_session_id(session)
    return parent_id or f"session-object:{id(session)}"


def _claim_subagent_name(parent_scope: str, name: str) -> object:
    """Reserve *name* for one working sub-agent of *parent_scope*.

    Raises ``RuntimeError`` while another sub-agent with that name is still
    working under the same main session.  Finished sub-agents release their
    name, so a later sub-agent may use it again.
    """
    with _REGISTRY_LOCK:
        key = (parent_scope, name)
        if key in _active_names:
            raise RuntimeError(
                f"Sub-agent name '{name}' is already in use by another currently "
                "running (working) subagent; wait for it to finish before starting "
                f"another subagent named '{name}'."
            )
        token = object()
        _active_names[key] = token
        return token


def _release_subagent_name(
    parent_scope: str, name: str, token: object
) -> None:
    """Release a name claim taken by :func:`_claim_subagent_name` (idempotent)."""
    with _REGISTRY_LOCK:
        key = (parent_scope, name)
        if _active_names.get(key) is token:
            _active_names.pop(key, None)


def _run_claim_key(session_id: str, scope: str = "") -> str:
    return _scoped_key(scope, session_id)


def _claim_session_run(session_id: str, scope: str = "") -> object:
    """Reserve *session_id* for one run and return its release token.

    Raises ``RuntimeError`` when another run already drives that session, which
    ``_prepare_run`` surfaces as a ``ToolError`` naming the conflict.
    """
    key = _run_claim_key(session_id, scope)
    with _REGISTRY_LOCK:
        if key in _active_runs:
            raise RuntimeError(
                f"Sub-agent '{session_id}' is currently running; wait for it to "
                "finish before resuming it with more work."
            )
        token = object()
        _active_runs[key] = token
        return token


def _release_session_run(
    session_id: str, token: object, scope: str = ""
) -> None:
    """Release a claim taken by :func:`_claim_session_run` (idempotent).

    The token comparison makes a late release from a superseded run a no-op, so
    a newer run's claim is never dropped by an older one finishing late.
    """
    key = _run_claim_key(session_id, scope)
    with _REGISTRY_LOCK:
        if _active_runs.get(key) is token:
            _active_runs.pop(key, None)


def _session_is_closed(session: Any) -> bool:
    """True when *session* has already been closed (nothing can prompt it).

    ``_closed`` is compared with ``is True`` on purpose: a stand-in session in a
    test (``MagicMock``) answers every attribute with a truthy mock, and must
    not be mistaken for a closed session.
    """
    if session is None:
        return True
    return getattr(session, "_closed", False) is True


async def _abandon_unlaunched(
    session: Any, session_id: str, is_reused: bool, scope: str = ""
) -> None:
    """Discard a resolved session whose run was rejected before it started.

    A freshly created scratch session is closed and forgotten so a rejected
    dispatch leaves nothing behind; a resumed session belongs to its owner and
    is only unregistered.  Never raises: this runs on an error path.
    """
    if is_reused:
        return
    from kimix.utils import close_session_async

    with contextlib.suppress(Exception):
        await close_session_async(session)
    _forget_child_session_record(session_id, scope)


# Live sub-agent session registry: sub-agent session id -> live SDK Session.
# Populated when the ``Agent`` tool spawns/resumes a sub-agent; used to
# resolve sessions for completion notices (``Steer.from_session`` needs
# ``session._cli.soul``) and for parent-close cascading.
_agent_sessions: dict[str, SdkSession] = {}


def _register_agent_session(
    session_id: str, session: SdkSession | None, scope: str = ""
) -> None:
    if session_id and session is not None:
        with _REGISTRY_LOCK:
            _agent_sessions[session_id] = session
            if scope:
                _agent_sessions[_scoped_key(scope, session_id)] = session


# Parent session id -> ids of the sub-agent sessions it spawned that are still
# alive.  The parent hands its sub-agents' ids to the model so it can resume
# them with ``subagent(session_id=...)``, which means those sessions are
# *continuable* — but only for as long as the parent session lives.  When the
# parent closes (CLI exit, web-server delete, destructor, process shutdown) the
# children are anonymous scratch sessions whose directories must go away with
# it, so the cascade below runs from a session close hook.
_children_by_parent: dict[str, set[str]] = {}

# Reverse lookup so forgetting a child (it closed on its own) is O(1).
_child_parent: dict[str, str] = {}


def _register_child_session(parent_id: str, child_id: str) -> None:
    """Remember that *parent_id* spawned the still-open session *child_id*."""
    if not parent_id or not child_id:
        return
    _ensure_close_hook_registered()
    with _REGISTRY_LOCK:
        _children_by_parent.setdefault(parent_id, set()).add(child_id)
        _child_parent[child_id] = parent_id


def _forget_child_session(child_id: str, parent_id: str | None = None) -> None:
    """Drop *child_id* from its parent's registry (it is closed/forgotten)."""
    with _REGISTRY_LOCK:
        if parent_id is not None:
            siblings = _children_by_parent.get(parent_id)
            if siblings is not None:
                siblings.discard(child_id)
                if not siblings:
                    _children_by_parent.pop(parent_id, None)
            if _child_parent.get(child_id) == parent_id:
                _child_parent.pop(child_id, None)
            return
        owner_id = _child_parent.pop(child_id, None)
        if owner_id is None:
            return
        siblings = _children_by_parent.get(owner_id)
        if siblings is None:
            return
        siblings.discard(child_id)
        if not siblings:
            _children_by_parent.pop(owner_id, None)


def _take_child_sessions(parent_id: str) -> list[str]:
    """Pop and return the sub-agent session ids registered for *parent_id*."""
    if not parent_id:
        return []
    with _REGISTRY_LOCK:
        child_ids = sorted(_children_by_parent.pop(parent_id, set()))
        for child_id in child_ids:
            if _child_parent.get(child_id) == parent_id:
                _child_parent.pop(child_id, None)
        return child_ids


def _forget_child_session_record(child_id: str, scope: str = "") -> None:
    """Drop every bookkeeping record of *child_id* (its session is gone)."""
    with _REGISTRY_LOCK:
        _unregister_entry(child_id)
        _unregister_agent_session(child_id, scope)
        _forget_child_session(child_id, scope or None)


def _release_child_session(
    child_id: str, parent_id: str = ""
) -> SdkSession | None:
    """Forget *child_id* and return the live session that has to be closed."""
    scope = parent_id
    with _REGISTRY_LOCK:
        session = _get_agent_session(child_id, scope)
        _forget_child_session_record(child_id, scope)
    return session if session is not None else _sdk_session_by_id(child_id)


async def _destroy_child_sessions_async(parent_id: str) -> list[str]:
    """Close and delete every sub-agent session spawned by *parent_id*.

    Called when the parent session closes or its conversation is cleared.  The
    children are anonymous sessions (see ``Agent._resolve_session``), so closing
    them also removes their ``.kimix_cache/<id>`` directories.  Best-effort: a
    child that cannot be closed is dropped anyway and its own destructor /
    shutdown callback still reclaims the directory.  Returns the child ids.
    """
    from kimix.utils import close_session_async

    destroyed: list[str] = []
    for child_id in _take_child_sessions(parent_id):
        session = _release_child_session(child_id, parent_id)
        if session is not None:
            with contextlib.suppress(Exception):
                await close_session_async(session)
        destroyed.append(child_id)
    with _REGISTRY_LOCK:
        stale_keys = [key for key in _active_names if key[0] == parent_id]
        for key in stale_keys:
            _active_names.pop(key, None)
    return destroyed


async def _on_parent_session_closed(session: Any) -> list[str]:
    """Session close hook: tear down the sub-agents of the closing session."""
    parent_id = _cli_session_id(session)
    if not parent_id:
        return []
    with _REGISTRY_LOCK:
        known = parent_id in _children_by_parent
    if not known:
        return []
    return await _destroy_child_sessions_async(parent_id)


# Registered once per process: every session closed through kimix (CLI exit,
# web server, the sub-agent store, the interpreter-shutdown hook) cascades to
# the sub-agent sessions it spawned.  ``register_session_close_hook`` lives in
# ``kimix.utils.session``, and ``kimi_cli`` must not import ``kimix`` at module
# load (``kimix`` depends on ``kimi_cli``), so registration is deferred into
# :func:`_ensure_close_hook_registered` and triggered the first time a child
# session is registered — always before the parent that owns it can close.
_close_hook_registered = False


def _ensure_close_hook_registered() -> None:
    global _close_hook_registered
    with _REGISTRY_LOCK:
        if _close_hook_registered:
            return
        from kimix.utils.session import register_session_close_hook

        register_session_close_hook(_on_parent_session_closed)
        _close_hook_registered = True


def _get_agent_session(session_id: str, scope: str = "") -> SdkSession | None:
    if not session_id:
        return None
    with _REGISTRY_LOCK:
        if scope:
            scoped = _agent_sessions.get(_scoped_key(scope, session_id))
            if scoped is not None:
                return scoped
        return _agent_sessions.get(session_id)


def _unregister_agent_session(session_id: str, scope: str = "") -> None:
    with _REGISTRY_LOCK:
        if scope:
            _agent_sessions.pop(_scoped_key(scope, session_id), None)
        _agent_sessions.pop(session_id, None)


def _cli_session_id(session: Any) -> str:
    """Best-effort session id for a (possibly SDK-wrapped) session object.

    ``kimi_cli.session.Session`` exposes ``.id`` directly; the SDK wrapper
    (``kimi_agent_sdk.Session``) keeps it at ``session._cli.session.id``.
    """
    if session is None:
        return ""
    raw = getattr(session, "id", None)
    if raw:
        return str(raw)
    cli = getattr(session, "_cli", None)
    cli_session = getattr(cli, "session", None) if cli is not None else None
    return str(getattr(cli_session, "id", None) or "")


def _session_work_dir(session: Any) -> KaosPath | None:
    """Best-effort working directory of a (possibly SDK-wrapped) session.

    ``kimi_cli.session.Session`` exposes ``.work_dir`` directly; the SDK
    wrapper (``kimi_agent_sdk.Session``) keeps it at
    ``session._cli.session.work_dir``. Returns ``None`` when the session has
    no resolvable work dir (callers fall back to the process CWD).
    """
    if session is None:
        return None
    raw = getattr(session, "work_dir", None)
    if raw:
        return raw if isinstance(raw, KaosPath) else KaosPath(str(raw))
    cli = getattr(session, "_cli", None)
    cli_session = getattr(cli, "session", None) if cli is not None else None
    nested = getattr(cli_session, "work_dir", None)
    if nested:
        return nested if isinstance(nested, KaosPath) else KaosPath(str(nested))
    return None


def _session_dir(session: Any, session_id: str) -> Path:
    """On-disk directory the SDK uses for *session_id* in *session*'s work dir.

    Delegates to ``kimi_agent_sdk._session._sdk_sessions_dir`` so this check can
    never drift from where the SDK actually stores sessions
    (``<work dir>/.kimix_cache/<session id>``).  A session without a work dir
    falls back to ``KaosPath('.')``, exactly like ``_create_session_async``.
    """
    from kimi_agent_sdk._session import _sdk_sessions_dir

    work_dir = _session_work_dir(session) or KaosPath(".")
    return _sdk_sessions_dir(work_dir) / session_id


def _sdk_session_by_id(session_id: str) -> SdkSession | None:
    """Fallback: find the live SDK session whose CLI session id matches.

    Sessions created through ``kimix.utils.session`` are tracked in
    ``_session_globals._live_sessions``; this rescues targets that were never
    explicitly registered via :func:`_register_agent_session`.
    """
    if not session_id:
        return None
    from kimix.utils import _globals as _session_globals

    for sdk in list(_session_globals._live_sessions):
        if _cli_session_id(sdk) == session_id:
            return sdk
    return None


def _register_entry(session_id: str, entry: AgentSessionEntry) -> None:
    with _REGISTRY_LOCK:
        _agent_entries[session_id] = entry


def _unregister_entry(session_id: str) -> None:
    with _REGISTRY_LOCK:
        _agent_entries.pop(session_id, None)


def _resolve_prompt(prompt: str, base_dir: Path | None) -> str:
    """Return the effective task text.

    ``prompt`` is either inline text, or ``@path`` referencing a file whose
    UTF-8 content becomes the prompt. Relative paths resolve against
    *base_dir* (the parent session work dir), falling back to the process
    CWD so retry hints pointing at the shared temp folder
    (``.kimix_cache/tmp_<pid>/<n>.md``, which is CWD-relative) resolve even
    when the session work dir differs from the process cwd.
    Raises FileNotFoundError when the referenced file is missing.
    """
    if not prompt.startswith("@"):
        return prompt
    rel = prompt[1:]
    base = base_dir if base_dir is not None else Path(".")
    path = Path(rel)
    if not path.is_absolute():
        candidate = base / path
        if not candidate.exists():
            candidate = path  # fall back to CWD-relative resolution
        path = candidate
    if not path.exists():
        raise FileNotFoundError(f"prompt file not found: {rel}")
    return path.read_text(encoding="utf-8", errors="replace")


def _prompt_saved_message(prompt: str, ext: str = ".md") -> str:
    """Save *prompt* to the shared temp folder; return a retry hint suffix.

    Returns "" for empty prompts. Format matches the bash tool so the LLM
    can retry with subagent(prompt="@<path>") without re-emitting the text.
    """
    if not prompt:
        return ""
    saved = _create_script_file(prompt, ext=ext)
    shown = _display_temp_path(saved)
    return (
        f"[prompt saved to {shown}] "
        f"Retry with subagent(prompt=@{shown})."
    )


# ---------------------------------------------------------------------------
# Sub-agent output files.
#
# Every run writes its result to ``<work dir>/.kimix_cache/temp_<session id>.md``
# and the tool hands the parent agent only that path, so a long report is read
# on demand instead of flooding the parent's context.  One file per sub-agent
# session: a resumed run overwrites its own file.
# ---------------------------------------------------------------------------

_OUTPUT_FILE_PREFIX = "temp_"
_OUTPUT_FILE_SUFFIX = ".md"
_OUTPUT_ID_MAX = 96

# Short reports are returned inline; longer ones get a head+tail preview plus
# the saved path and artifact id.
_REPORT_INLINE_MAX_CHARS = 8_000
_REPORT_PREVIEW_MAX_CHARS = 4_000
_MAX_CONCURRENT_SUBAGENT_RUNS = 8
_MAX_CONCURRENT_SUBAGENT_RUNS = 8
# Characters kept verbatim in the file name; anything else (path separators,
# spaces, ``:``, unicode) is flattened to ``_`` so a caller-supplied session id
# can never escape ``.kimix_cache`` or break the write.
_SAFE_ID_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
)


def _output_file_name(session_id: str) -> str:
    """``temp_<session id>.md`` with path-hostile characters flattened."""
    safe = "".join(c if c in _SAFE_ID_CHARS else "_" for c in session_id)[:_OUTPUT_ID_MAX]
    if not safe.strip("._"):
        safe = "unknown"
    return f"{_OUTPUT_FILE_PREFIX}{safe}{_OUTPUT_FILE_SUFFIX}"


def _write_subagent_output(session: Any, session_id: str, content: str) -> str:
    """Save a sub-agent result and return the *path* it was written to.

    Primary location: ``<work dir>/.kimix_cache/temp_<session id>.md`` (next to
    the SDK sessions, see ``_sdk_sessions_dir``).  When that write fails the
    text is retried in the shared temp folder (``.kimix_cache/tmp_<pid>``) so a
    result is never lost.  ``""`` is returned only when *no* write succeeded —
    the caller then reports the failure without echoing the text.
    """
    from kimi_agent_sdk._session import _sdk_sessions_dir

    try:
        work_dir = _session_work_dir(session) or KaosPath(".")
        path = _sdk_sessions_dir(work_dir) / _output_file_name(session_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, content, encoding="utf-8")
    except Exception:
        pass
    else:
        return _display_output_path(path)
    try:
        return _display_temp_path(_create_script_file(content, ext=_OUTPUT_FILE_SUFFIX))
    except Exception:
        return ""


def _persist_subagent_report_artifact(
    session: Any,
    session_id: str,
    output_text: str,
    output_file: str,
    *,
    tool_name: str = "subagent",
) -> str | None:
    """Guarded: persist the sub-agent report in the ArtifactStore.

    The primary output file/message stays byte-identical; this only adds a
    durable content-addressed copy (``kind="subagent_report"``) when the
    parent session exposes a session directory.
    """
    try:
        if session is None or not output_text:
            return None
        from kimi_cli.soul.artifact_store import store_artifact

        return store_artifact(
            session,
            kind="subagent_report",
            text=output_text,
            meta={
                "source_path": output_file,
                "session_id": session_id,
                "tool_name": tool_name,
            },
        )
    except Exception:  # noqa: BLE001 — artifact archival never breaks subagent runs
        return None


def _display_output_path(path: Path) -> str:
    """Short forward-slashed form of *path*, relative to the process cwd.

    A cwd-relative path (``.kimix_cache/temp_<session id>.md``) is what the
    parent agent expects; a work dir outside the cwd yields the absolute path.
    """
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve())).replace("\\", "/")
    except (OSError, ValueError):
        return str(path).replace("\\", "/")


def _output_message(
    session_id: str,
    saved: str,
    report_text: str = "",
    *,
    artifact_id: str | None = None,
) -> str:
    """Return the report inline (bounded preview when long) plus file/session pointers."""
    if not report_text:
        if saved:
            return f"Output saved to {saved}\nSession ID: {session_id}"
        return f"Output could not be saved to a file\nSession ID: {session_id}"
    if len(report_text) <= _REPORT_INLINE_MAX_CHARS:
        lines = [report_text, "", "---", f"Session ID: {session_id}"]
        if saved:
            lines.append(f"Output saved to: {saved}")
        return "\n".join(lines)
    preview = fold_text_preview(report_text, _REPORT_PREVIEW_MAX_CHARS)
    lines = [
        (
            f"[report preview: {preview.original_chars} chars / "
            f"{preview.original_lines} lines; showing first {preview.head_chars} + "
            f"last {preview.tail_chars} chars]"
        ),
        preview.text,
        "",
        f"Session ID: {session_id}",
    ]
    if saved:
        lines.append(f"Output saved to: {saved}")
    if artifact_id:
        lines.append(f"Full report also archived as artifact: {artifact_id}")
    lines.append("Read the saved file only if you need details beyond this preview.")
    return "\n".join(lines)


class SubAgentParams(BaseModel):
    model_config = {"populate_by_name": True}

    name: str = Field(
        description=(
            "Required unique name for this sub-agent session, e.g. 'researcher'. "
            "The name is the session name used in outputs, output file names and "
            "list_agents. Within one main agent session a name cannot be shared "
            "by two currently working sub-agents; the name is released as soon as "
            "a sub-agent is done and can then be used again."
        ),
    )
    prompt: str = Field(
        validation_alias=AliasChoices("prompt", "task"),
        description=(
            "The complete, self-contained task for the subagent. Inline text, "
            "or @path to read the task from a file. Only one prompt is allowed "
            "per tool call; use separate calls to delegate multiple tasks. "
            + accepts_alias_text("prompt", "task", word=False)
        ),
    )
    session_id: str | None = Field(
        default=None,
        alias="session",  # common LLM variant
        description=(
            "Session ID to resume an existing sub-agent session. Sub-agent "
            "sessions are scratch: one created here is anonymous, so its dir is "
            "deleted on close and the id then resumes from a fresh conversation. "
            "One session id can only be driven by one run at a time. "
            + accepts_alias_text("session_id", "session", word=False)
        ),
    )
    close_session: bool | None = Field(
        default=None,
        description=(
            "Close the subagent session after this prompt. Unset (default): "
            "the run closes it, since sub-agent sessions are scratch. Set "
            "false to keep it open so its id stays listed by list_agents and "
            "resumable. Closing deletes the scratch dir (`.kimix_cache/<id>`), "
            "so the session can no longer be resumed with its history."
        ),
    )
    return_history: bool = Field(
        default=False,
        description="Return the full conversation history in extras.",
    )
    history_format: Literal["json", "markdown", "summary"] = Field(
        default="json",
        description="json: raw turns as JSON. markdown: transcript with headings. summary: what the sub-agent did.",
    )
    inherit_context: bool = Field(
        default=False,
        description=(
            "For a NEW session, initialize it by copying the parent session's "
            "context (conversation history so far) into the sub-agent's id, like "
            "the CLI `/store`+`/load`, and resume from that copy. Ignored when "
            "`session_id` resolves to an active session (reused as-is)."
        ),
    )

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        name = value.strip()
        if not name:
            raise ValueError("name must not be empty")
        if len(name) > _OUTPUT_ID_MAX:
            raise ValueError(f"name must be at most {_OUTPUT_ID_MAX} characters")
        forbidden = set('<>:"/\\|?*')
        if any(ch in forbidden or ord(ch) < 32 for ch in name):
            raise ValueError(
                "name must not contain path separators, wildcards or control characters"
            )
        if name in {".", ".."} or name.endswith((" ", ".")):
            raise ValueError("name must be a safe non-empty session name")
        return name


@dataclass
class _PreparedRun:
    """Everything ``_execute`` needs, resolved before a run starts.

    ``params.close_session`` already holds the *effective* value, and
    ``claim`` is this run's reservation of ``session_id`` (see
    :func:`_claim_session_run`), released when the run finishes.
    """

    params: SubAgentParams
    session: Any
    session_id: str
    is_reused: bool
    prompt: str
    claim: object
    name: str = ""
    name_claim: object | None = None
    claim_scope: str = ""


def _is_session_run_active(session_id: str, scope: str = "") -> bool:
    with _REGISTRY_LOCK:
        if scope and _run_claim_key(session_id, scope) in _active_runs:
            return True
        return session_id in _active_runs


def _get_store(session: Session) -> AgentSessionStore:
    store = session.custom_data.get("agent_conversation_store")
    if store is None:
        # The store keeps sessions alive across ``subagent`` calls; tell the
        # module registries when it releases one (LRU eviction) so nothing keeps
        # pointing at a closed session, and keep eviction away from a session a
        # run is currently driving.
        scope = _parent_scope(session)
        store = AgentSessionStore(
            on_close=lambda child_id: _forget_child_session_record(child_id, scope),
            is_busy=lambda child_id: _is_session_run_active(child_id, scope),
        )
        session.custom_data["agent_conversation_store"] = store
    return store


class _AgentConversationCollector:
    def __init__(self) -> None:
        self.turns: list[ConversationTurn] = []
        self.text_buffer: list[str] = []
        self.think_buffer: list[str] = []
        self.tool_buffer: list[str] = []
        self.last_msg_type: MessageType | None = None

    def _finalize_previous(self) -> None:
        if self.text_buffer:
            text = "".join(self.text_buffer)
            self.text_buffer.clear()
            self.turns.append(ConversationTurn(
                role="assistant",
                content=text,
                timestamp=time.time(),
                metadata={"type": "text"},
            ))
        if self.think_buffer:
            text = "".join(self.think_buffer)
            self.think_buffer.clear()
            self.turns.append(ConversationTurn(
                role="assistant",
                content=text,
                timestamp=time.time(),
                metadata={"type": "thinking"},
            ))
        if self.tool_buffer:
            text = "".join(self.tool_buffer)
            self.tool_buffer.clear()
            self.turns.append(ConversationTurn(
                role="tool",
                content=text,
                timestamp=time.time(),
                metadata={"type": "tool_call"},
            ))

    def consume(self, text: str, msg_type: MessageType) -> None:
        from kimix.ui.printing import MessageType

        if msg_type == MessageType.Text:
            if self.last_msg_type not in (None, MessageType.Text):
                self._finalize_previous()
            self.text_buffer.append(text)
        elif msg_type == MessageType.Thinking:
            if self.last_msg_type not in (None, MessageType.Thinking):
                self._finalize_previous()
            self.think_buffer.append(text)
        elif msg_type in (MessageType.ToolCalling, MessageType.ToolCallingPart):
            if self.last_msg_type not in (None, MessageType.ToolCalling, MessageType.ToolCallingPart):
                self._finalize_previous()
            if text:
                self.tool_buffer = [text]
        elif msg_type == MessageType.ToolResult:
            self._finalize_previous()
            self.turns.append(ConversationTurn(
                role="tool",
                content=text,
                timestamp=time.time(),
                metadata={"type": "tool_result"},
            ))
        self.last_msg_type = msg_type

    def finalize_user_turn(self, prompt: str) -> None:
        self._finalize_previous()
        self.turns.append(ConversationTurn(
            role="user",
            content=prompt,
            timestamp=time.time(),
        ))

    def finalize_assistant_turn(self) -> str:
        self._finalize_previous()
        output_parts: list[str] = []
        for turn in self.turns:
            if (
                turn.role == "assistant"
                and turn.metadata is not None
                and turn.metadata.get("type") == "text"
            ) and isinstance(turn.content, str):
                output_parts.append(turn.content)
        return "".join(output_parts)


def _looks_like_soul(candidate: Any) -> bool:
    """Whether *candidate* is a usable soul double (not a ``MagicMock``)."""
    if candidate is None:
        return False
    if type(candidate).__module__.startswith("unittest.mock"):
        return False
    return callable(getattr(candidate, "is_running", None))


def _parent_soul_from(session: Any, runtime: Runtime | None) -> Any:
    """Resolve the parent/main agent's ``KimiSoul`` for a subagent ``ask`` bridge.

    ``runtime.soul`` is set by :class:`KimiSoul` on construction and is the
    authoritative reference.  Older/test sessions built without a ``Runtime``
    dependency fall back to the live SDK session registry, then to a soul
    attribute on the session object itself.  Returns ``None`` when no soul can
    be found (callers then fall back to prompting the parent session).
    """
    if runtime is not None:
        candidate = getattr(runtime, "soul", None)
        if _looks_like_soul(candidate):
            return candidate
    parent_id = _cli_session_id(session)
    if parent_id:
        sdk_session = _sdk_session_by_id(parent_id)
        if sdk_session is not None:
            candidate = getattr(getattr(sdk_session, "_cli", None), "soul", None)
            if _looks_like_soul(candidate):
                return candidate
    for name in ("soul", "_soul"):
        candidate = getattr(session, name, None)
        if _looks_like_soul(candidate):
            return candidate
    return None


def _weaker_provider(session: Any, role: str = "sub_agent") -> bool:
    """True when the child for *role* runs a different LLM than *session* itself.

    ``kimix`` registers the configured sub-providers on ``kimix.base`` and the
    per-session provider on ``custom_config``; a sub-provider entry naming a
    different model/endpoint than this session's provider means the child runs
    on a cheaper, less capable model (see ``kimix.utils.config``). A session
    carrying an explicit ``chat_provider`` hands that same object to its
    children, so the model is identical whatever the provider dict says.
    Never raises: an unreadable config means "cannot tell", reported as False.
    """
    try:
        from kimix.utils.config import sub_provider_differs

        custom_config = getattr(session, "custom_config", None) or {}
        if custom_config.get("chat_provider") is not None:
            return False
        return sub_provider_differs(role, custom_config.get("provider_dict"))
    except Exception:
        return False


# Appended to the tool description when the child runs on a weaker provider: the
# parent must know it cannot assume the sub-agent's knowledge or correctness.
_WEAKER_PROVIDER_NOTE = (
    " NOTE: subagents here run on a different, weaker model than yours, so they "
    "know less than you do — the prompt must carry every fact, path and "
    "constraint they need. They may also fail to finish or return subtly wrong "
    "work, so always review and verify their output before relying on it."
)


def _skip_if_subagent_disabled(session: Session, config: Config | None) -> None:
    """Skip every subagent tool when disabled for this session.

    Workspace JSON takes precedence over the typed CLI config.  Missing values
    preserve the historical default of enabling subagents.
    """
    custom_config = getattr(session, "custom_config", None) or {}
    config_json = custom_config.get("config_json", {})
    if not isinstance(config_json, dict):
        config_json = {}
    default_enabled = config.subagent if config is not None else True
    if config_json.get("subagent", default_enabled) is False:
        raise SkipThisTool()


def _parent_show_thinking_stream(session: Any, config: Config | None) -> bool | None:
    """The main agent's ``show_thinking_stream`` setting, for a sub-agent run.

    Reasoning display is a preference of the session that owns the terminal,
    and a sub-agent prints on that same console; its own session carries a
    fresh default, so without passing this down a delegate would either dump
    raw reasoning into a collapsed main run or hide it from a streaming one.

    Resolution mirrors the main agent's own prompt loop
    (``kimix.utils.prompting._resolve_show_thinking_stream``) over the sources this
    tool can see: a per-session ``custom_config`` override — the workspace JSON
    that produced the typed config — then the ``Config`` the parent runtime
    handed this tool.  ``None`` means "cannot tell": the child's prompt then
    falls back to its own session config.
    """
    try:
        custom_config = getattr(session, "custom_config", None) or {}
    except Exception:
        custom_config = {}
    if isinstance(custom_config, dict):
        config_json = custom_config.get("config_json")
        if isinstance(config_json, dict):
            raw = config_json.get("show_thinking_stream")
            if isinstance(raw, bool):
                return raw
        raw = custom_config.get("show_thinking_stream")
        if isinstance(raw, bool):
            return raw
    value = getattr(config, "show_thinking_stream", None)
    if isinstance(value, bool):
        return value
    return None


def _inject_constraint_ledger(
    prompt: str, session: Any, config: Config | None
) -> str:
    """Prepend active working-state constraints as plain Markdown text.

    Never uses ``<system-reminder>`` so user directives survive delegation
    verbatim.  Failure-isolated: any error returns *prompt* unchanged.
    """
    control = getattr(config, "loop_control", None)
    if session is None or getattr(control, "constraint_ledger_enabled", True) is not True:
        return prompt
    try:
        from kimi_cli.soul.constraint_ledger import (
            CONSTRAINT_BLOCK_HEADER,
            ConstraintLedger,
        )

        if CONSTRAINT_BLOCK_HEADER in prompt:
            return prompt
        ledger = getattr(session, "constraint_ledger", None)
        if ledger is None:
            session_dir = getattr(session, "dir", None)
            if session_dir is not None:
                ledger_path = (
                    Path(str(session_dir)) / ".kimix_cache" / "constraint_ledger.jsonl"
                )
                if ledger_path.exists():
                    ledger = ConstraintLedger(ledger_path)
        if ledger is not None:
            max_tokens = getattr(control, "constraint_ledger_max_tokens", 500)
            rendered = ledger.render_for_prompt(max_tokens=max_tokens)
            if isinstance(rendered, str) and rendered:
                return f"{rendered}\n\n{prompt}"
    except Exception:  # noqa: BLE001 — failure-isolated
        pass
    return prompt


class Agent(CallableTool2):
    name: str = "subagent"
    # Delegating tasks is a primary worker/boss action: keep `subagent` in the
    # initial tool list instead of withholding it behind `tool_search`.
    first_class: ClassVar[bool] = True
    brief_description: ClassVar[str] = "Delegate a task to a subagent and get its report."
    description: str = (
        "Delegate a self-contained task to a subagent (own context; blocks until "
        "done). `name` is required (session name/id): unique among working "
        "subagents in this session, released when done. One call runs exactly one "
        "subagent. Short reports are returned inline; long reports return a "
        "bounded head+tail preview plus the saved report path "
        "(`.kimix_cache/temp_<session_id>.md`) and artifact id — only `read` the "
        "saved file when you need details beyond the preview. The subagent cannot "
        "see this conversation, so pass a complete prompt. For multiple tasks, "
        "make separate tool calls; one run per name. `close_session: false` keeps "
        "the session resumable via subagent(name=...); otherwise it closes, and "
        "closing the parent deletes its subagents' scratch dirs."
    )
    params: type[SubAgentParams] = SubAgentParams

    def __init__(
        self,
        session: Session,
        config: Config | None = None,
        runtime: Runtime | None = None,
    ):
        super().__init__()
        _skip_if_subagent_disabled(session, config)
        self._session = session
        # The parent runtime's Config (``Config: runtime.config`` tool dep).  It
        # carries the main agent's display preferences — notably
        # ``show_thinking_stream`` — which every sub-agent run must follow: the
        # child prints on the parent's console.
        self._config = config
        # Owning parent runtime, used to resolve the parent soul for the
        # sub-agent ``ask`` bridge.  Optional so direct instantiation in tests
        # keeps working; the toolset injects it from the Runtime dependency.
        self._runtime = runtime
        # One bridge per parent tool instance: lazy and runtime-only, so it is
        # only created when a sub-agent session is actually prepared and shared
        # (serialized) by sibling sub-agents of the same parent.
        self._ask_bridge: Any | None = None
        self._semaphore = asyncio.Semaphore(_MAX_CONCURRENT_SUBAGENT_RUNS)
        # Pristine definition (the class description) plus, once the config says
        # the child runs on a weaker provider, a cached copy carrying the
        # warning. See :meth:`base`.
        self._plain_base: Tool = self._base
        self._weaker_base: Tool | None = None

    @property
    def base(self) -> Tool:
        """Tool definition, warning the parent when the child is a weaker model.

        The provider decision is final only after the toolset (and thus this
        tool) exists — ``kimix`` sets the session provider right after creating
        the session — so the warning is resolved when the definition is read
        (once per model request) rather than in ``__init__``.
        """
        if not _weaker_provider(self._session):
            return self._plain_base
        if self._weaker_base is None:
            self._weaker_base = self._plain_base.model_copy(
                update={
                    "description": self._plain_base.description + _WEAKER_PROVIDER_NOTE
                }
            )
        return self._weaker_base

    # NOTE: there is deliberately no ``__del__`` here.  The sub-agent sessions
    # belong to the *parent session*, not to this tool object: throwaway
    # instances are created all the time (the whole toolset is rebuilt on
    # ``/clear``) while the parent
    # conversation keeps running.  Reaping them from ``__del__`` therefore used
    # to wipe the parent's sub-agent store — and would delete its live sessions —
    # whenever such a helper was garbage collected.  Teardown happens where the
    # session lifecycle says so: ``kimix.utils.session`` runs the close hooks
    # (``_on_parent_session_closed``) when the parent session is closed, cleared
    # or destroyed at process exit.

    async def __call__(self, params: SubAgentParams) -> ToolReturnValue:
        if self._session is not None and self._session.custom_config.get("is_sub_agent"):
            return ToolError(
                output='',
                message='Recursive sub-agent call detected',
                brief='sub-agent recursively'
            )
        # Budget guard: refuse to spawn a subagent once the hard task budget
        # is exhausted.
        if self._runtime is not None:
            soul = getattr(self._runtime, "soul", None)
            block_reason = getattr(soul, "budget_dispatch_block_reason", None)
            if callable(block_reason):
                reason = block_reason()
                if isinstance(reason, str) and reason:
                    return ToolError(output="", message=reason, brief="budget exhausted")
        try:
            # Hold the slot for prepare + execute so concurrency actually caps runs.
            async with self._semaphore:
                prepared = await self._prepare_run(params)
                return await self._execute(prepared)
        except Exception as exc:
            return ToolError(
                output="",
                message=str(exc),
                brief="Failed to create sub-agent session",
            )

    async def _prepare_run(self, params: SubAgentParams) -> _PreparedRun:
        """Resolve the target session, claim it, and build the effective prompt.

        Everything that can fail synchronously — ``@file`` prompt resolution,
        session creation, the busy-session check — happens here, before any
        prompt starts, so errors surface in the caller. The prompt text is
        resolved first so a bad ``@path`` cannot leave a freshly created session
        orphaned.
        """
        # Resolve @file prompt references to the full task text *before* any
        # session is created or resumed: a missing/invalid prompt file must not
        # leave a freshly created (or inherited) session orphaned. This ordering
        # is observably equivalent for the single-run path (the parent work dir
        # and the prompt text do not depend on the child session).
        work_dir = _session_work_dir(self._session)
        base_dir = Path(str(work_dir)) if work_dir is not None else Path(".")
        task_text = _resolve_prompt(params.prompt, base_dir)

        # Handle very long prompts by offloading to a shared temp file.
        prompt_bytes = task_text.encode('utf-8')
        if len(prompt_bytes) > 100 * 1024:
            temp_path = _create_script_file(task_text, ext=".md")
            task_prompt = f"Please read the task from `{_display_temp_path(temp_path)}` and execute it."
        else:
            task_prompt = task_text

        # Inject active working-state constraints into dispatched subagent prompts
        # as plain Markdown text (never <system-reminder>) so user directives survive
        # delegation verbatim.
        prompt = _inject_constraint_ledger(task_prompt, self._session, self._config)

        # Reserve the sub-agent name *before* creating or resuming any session:
        # two racing calls with the same name would otherwise both materialize a
        # session before the one-run-per-session claim rejects the loser, and
        # the loser's cleanup could clobber the winner's registrations.  Names
        # are scoped to this main session and released when the run finishes.
        scope = _parent_scope(self._session)
        name_claim = _claim_subagent_name(scope, params.name)
        try:
            session, session_id, is_reused = await self._resolve_session(params)
            _get_store(self._session)

            # A session mid-run cannot take another prompt (the SDK raises
            # ``SessionStateError("Session is already running")`` which
            # ``prompt_async`` turns into a cancel of that session) — reject it up
            # front with real guidance.
            if isinstance(getattr(session, "_cancel_event", None), asyncio.Event):
                await _abandon_unlaunched(session, session_id, is_reused, scope)
                raise RuntimeError(
                    f"Sub-agent '{session_id}' is currently running; wait for it "
                    "to finish before resuming it with more work."
                )

            # Reserve the session for this run *before* returning.  Two runs on one
            # session would fight over the same SDK cancel event: the second
            # prompt() raises "Session is already running", and prompt_async reacts
            # to any prompt error by cancelling the session — aborting the sibling
            # run, whose session is then closed by the finishing run, leaving the
            # loser with an opaque "Session is closed".  The ``_cancel_event`` check
            # above cannot see every race between concurrent tool calls preparing
            # and starting their runs.
            try:
                claim = _claim_session_run(session_id, scope)
            except RuntimeError:
                await _abandon_unlaunched(session, session_id, is_reused, scope)
                raise

            # Effective close policy: a sub-agent session is scratch space, so the
            # run closes it unless the caller explicitly asked to keep it (an open
            # session stays listed by list_agents and resumable).
            effective_close = True if params.close_session is None else params.close_session
            effective_params = params.model_copy(update={"close_session": effective_close})
            return _PreparedRun(
                params=effective_params,
                session=session,
                session_id=session_id,
                is_reused=is_reused,
                prompt=prompt,
                claim=claim,
                name=params.name,
                name_claim=name_claim,
                claim_scope=scope,
            )
        except BaseException:
            _release_subagent_name(scope, params.name, name_claim)
            raise

    async def _execute(self, prepared: _PreparedRun) -> ToolReturnValue:
        import kimix.utils as utils
        from kimix.utils import close_session_async

        session = prepared.session
        session_id = prepared.session_id
        params = prepared.params
        scope = prepared.claim_scope or _parent_scope(self._session)
        store = _get_store(self._session)

        try:
            # A session that was closed between preparation and this point (an
            # ``interrupt_agent`` on a queued run, or a parent-close cascade)
            # cannot be prompted: the SDK would raise the opaque
            # ``SessionStateError("Session is closed")``. Report it as the
            # interruption it is instead of attempting the prompt.
            if _session_is_closed(session):
                return ToolError(
                    output="",
                    message=(
                        f"Sub-agent '{session_id}' was closed before this run "
                        "started (interrupted, or its parent session closed). "
                        "Start it again without `session_id` to run a fresh "
                        "sub-agent."
                    ),
                    brief="sub-agent session closed",
                )

            collector = _AgentConversationCollector()
            collector.finalize_user_turn(prepared.prompt)

            def output_function(text: str, msg_type: MessageType) -> None:
                if text:
                    collector.consume(text, msg_type)

            err_msg: str | None = None
            try:
                await utils.prompt_async(
                    prompt_str=prepared.prompt,
                    session=session,
                    output_function=output_function,
                    info_print=False,
                    merge_wire_messages=True,
                    format_output=True,
                    # This run's outcome is reported by *this* tool, so the child
                    # must not swallow its own failure: with the default
                    # ``ensure_todo_finished=True`` a broken prompt becomes a
                    # silent "(no text output)" success plus the confusing
                    # "Prompt error (gracefully handled)" / "prompt failed."
                    # pair on the shared console.  Let the error through and
                    # turn it into a real tool error below.
                    ensure_todo_finished=False,
                    # The child prints on this session's console, so it follows
                    # the *main* agent's reasoning-display setting instead of
                    # its own fresh session default (the source of truth for the
                    # main agent's own prompts).
                    show_thinking_stream=_parent_show_thinking_stream(
                        self._session, self._config
                    ),
                )
            except Exception as e:
                err_msg = str(e)
                collector.turns.append(ConversationTurn(
                    role="error",
                    content=err_msg,
                    timestamp=time.time(),
                    metadata={"error_type": type(e).__name__},
                ))

            output_text = collector.finalize_assistant_turn()
            if not output_text:
                output_text = "(no text output)"

            # Short reports are returned inline; long ones get a bounded preview
            # plus the saved report path and artifact id.
            output_file = _write_subagent_output(self._session, session_id, output_text)
            artifact_id = _persist_subagent_report_artifact(
                self._session, session_id, output_text, output_file
            )
            output = _output_message(
                session_id, output_file, output_text, artifact_id=artifact_id
            )

            if err_msg:
                # The prompt is intentionally not echoed in the brief: it is
                # streamed live (formatted and colored) by the CLI printer
                # while the tool call is generated (see kimix.base), so
                # printing it here would show it twice.
                saved_suffix = _prompt_saved_message(prepared.prompt)  # full effective prompt actually sent
                if _session_is_closed(session):
                    # Never surface the SDK's opaque "Session is closed": name
                    # what happened (the session went away under the run) and
                    # say how to get the result again.
                    message = (
                        f"Sub-agent '{session_id}' was closed while it was "
                        "running (interrupted, or its parent session closed), "
                        "so its output is incomplete."
                    )
                    if saved_suffix:
                        message = f"{message} {saved_suffix}"
                else:
                    message = f"{err_msg} {saved_suffix}".strip() if saved_suffix else err_msg
                result = ToolError(
                    output=output,
                    message=message,
                    brief="sub-agent task failed",
                )
                extras = self._build_extras(
                    params,
                    session_id,
                    collector.turns,
                    "closed",
                    output_file=output_file,
                )
                if saved_suffix:
                    prompt_file = saved_suffix.split("[prompt saved to ", 1)[1].split("]", 1)[0]
                    extras["prompt_file"] = prompt_file
                result.extras = extras
                await close_session_async(session)
                store.close(session_id)
                _unregister_entry(session_id)
                _unregister_agent_session(session_id, scope)
                _forget_child_session(session_id, scope)
                return result

            extras = self._build_extras(
                params,
                session_id,
                collector.turns,
                "closed" if params.close_session else "continued",
                output_file=output_file,
            )

            await self._update_store(
                params, session, session_id, prepared.is_reused, collector.turns
            )

            result = ToolOk(
                output=output,
                brief="Sub-agent task completed",
            )
            result.extras = extras
            return result

        except Exception as exc:
            return ToolError(
                output="",
                message=str(exc),
                brief="Failed to create sub-agent session",
            )
        finally:
            # The run owns the session (and its name) from preparation until
            # here; releasing both lets later calls resume the same session and
            # reuse the name.
            _release_session_run(session_id, prepared.claim, prepared.claim_scope)
            if prepared.name_claim is not None and prepared.name:
                _release_subagent_name(
                    scope, prepared.name, prepared.name_claim
                )

    def _build_extras(
        self,
        params: SubAgentParams,
        session_id: str,
        turns: list[ConversationTurn],
        status: str,
        output_file: str = "",
        **extra: Any,
    ) -> dict[str, Any]:
        """Build the shared extras dict for ``Agent`` result branches.

        Every branch includes ``session_id``, ``status`` and ``turn_count``;
        ``output_file`` is added when the result was saved to disk (the path
        the parent reads for the full text) and ``conversation_history`` when
        ``params.return_history`` is set. Branch-specific keys are passed as
        keyword extras (e.g. ``question`` for the awaiting-response branch).
        """
        extras: dict[str, Any] = {
            "name": params.name,
            "session_id": session_id,
            "status": status,
            "turn_count": len(turns),
            **extra,
        }
        if output_file:
            extras["output_file"] = output_file
        if params.return_history:
            extras["conversation_history"] = self._format_history(
                turns, params.history_format
            )
        return extras

    def _format_history(self, turns: list[ConversationTurn], format: str) -> list[dict[str, Any]] | str:
        """Format conversation turns according to history_format."""
        if format == "json":
            return _history_as_json(turns)
        if format == "markdown":
            return _history_as_markdown(turns)
        if format == "summary":
            return _history_as_summary(turns)
        return []

    async def _resolve_session(self, params: SubAgentParams) -> tuple[Any, str, bool]:
        import kimix.base as base
        from kimix.utils import _create_session_async
        from kimix.utils.system_prompt import SystemPromptType

        store = _get_store(self._session)
        scope = _parent_scope(self._session)

        # The explicit session id is still honoured for resuming sessions that
        # were created before names became the identifier, but a fresh start
        # uses the required sub-agent name as its session name / id instead of
        # generating a hex uuid.
        target_id = params.session_id or params.name
        if target_id:
            entry = store.get(target_id)
            # ``entry.is_active`` alone is not enough: an entry can still be
            # registered while its session object is already closed (closed
            # externally, or clobbered by a late update from an older run).
            # Reusing a closed session makes the next prompt fail with an
            # opaque ``SessionStateError("Session is closed")``, so fall
            # through to a fresh session for the id instead.
            if (
                entry is not None
                and entry.is_active
                and not _session_is_closed(entry.session)
            ):
                entry.last_accessed = time.time()
                entry.name = params.name
                _register_entry(target_id, entry)
                self._register_agent_sessions(entry.session, target_id)
                self._refresh_reused_ask_bridge(entry.session)
                return entry.session, target_id, True

        session_id = target_id

        # Sub-agent sessions are scratch space owned by this tool: it creates
        # them here and closes them again on ``close_session`` (the default), on
        # LRU eviction and on ``interrupt_agent``.  They must therefore be
        # *anonymous* — the SDK only deletes ``<work dir>/.kimix_cache/<id>``
        # when an anonymous session closes (``kimi_agent_sdk.Session.close``),
        # so a non-anonymous sub-agent leaves its session directory behind for
        # good, and that stale directory is then indexed as a user session by
        # the web UI (``kimix.server.session_manager`` lists ``.kimix_cache``
        # through ``CliSession.list``).
        #
        # Exception: a caller-supplied session id whose directory already exists
        # was *not* created here (a previously saved sub-agent conversation, or
        # a named session the caller owns), so it is resumed as a durable, named
        # session and its files are left alone.
        #
        # Evaluated before ``inherit_context`` copies the parent directory in,
        # so the copied scratch session stays anonymous.
        anonymous = not _session_dir(self._session, session_id).exists()

        # Inherit the parent agent's context: copy the parent session
        # directory into the new sub-agent session id (mirrors the CLI
        # `/store` + `/load` logic in src/kimix/cli_impl/commands.py) so the
        # resumed sub-agent starts from the parent's conversation so far.
        inherited = False
        if params.inherit_context:
            await self._inherit_parent_context(session_id)
            inherited = True

        custom_config = self._session.custom_config
        chat_provider = custom_config.get("chat_provider")
        default_sub_provider = (
            base.get_default_sub_provider("sub_agent")
            or custom_config.get("provider_dict", base._default_provider)
        )

        from kimi_cli.soul.token_ledger import ledger_from_session

        parent_ledger = None
        if self._runtime is not None:
            parent_ledger = getattr(self._runtime, "token_ledger", None)
        if parent_ledger is None:
            parent_ledger = ledger_from_session(self._session)
        session = await _create_session_async(
            session_id=session_id,
            work_dir=_session_work_dir(self._session),
            agent_file=base._default_agent_file_dir / 'agent_subagent.json',
            agent_type=SystemPromptType.TrivialSubAgent,
            provider_dict=default_sub_provider,
            chat_provider=chat_provider,
            resume=True,
            anonymous=anonymous,
            # A differently-configured sub-agent provider is taken to be the
            # cheaper model: tell the child in its prompt to give up on tasks
            # beyond it and to hand back its doubts for review.
            weaker_provider=_weaker_provider(self._session),
            # The ask tool is loaded from agent_subagent.json and gated by a
            # runtime-only bridge in custom_data: inject it before the child
            # toolset is built so the sub-agent can ask the parent/main agent.
            custom_data=self._ask_bridge_custom_data(),
            token_ledger=parent_ledger,
            token_ledger_agent_id=session_id,
            token_ledger_call_kind="subagent",
        )

        sub_custom_config = session.get_custom_config()
        if sub_custom_config is not None:
            sub_custom_config['is_sub_agent'] = True

        if inherited:
            await self._reset_inherited_system_prompt(session)

        # A fresh session for this id: any tombstone left by an earlier
        # close (interrupt_agent / close_session) is stale now — the new run
        # owns the id and registers normally at the end of its run.
        store.discard_closed(session_id)
        self._register_agent_sessions(session, session_id)

        return session, session_id, False

    def _ask_bridge_custom_data(self) -> dict[str, Any]:
        """Build the child session's ``custom_data`` enabling the ``ask`` tool.

        A parent that already carries a bridge (the supervisor workflow's
        Student session) passes that exact bridge down, so a Student's nested
        sub-agent asks the supervisor rather than the Student.  Otherwise the
        parent/main agent gets one :class:`MainAgentAskBridge` shared by this
        tool instance's sub-agents.
        """
        from kimi_cli.tools.ask import BRIDGE_CUSTOM_DATA_KEY, MainAgentAskBridge

        session_data = getattr(self._session, "custom_data", None)
        if isinstance(session_data, dict):
            existing = session_data.get(BRIDGE_CUSTOM_DATA_KEY)
            if existing is not None:
                return {BRIDGE_CUSTOM_DATA_KEY: existing}
        parent_soul = _parent_soul_from(self._session, self._runtime)
        if self._ask_bridge is None:
            self._ask_bridge = MainAgentAskBridge(self._session, parent_soul)
        else:
            # The tool instance can be shared across a temporary soul (e.g.
            # ``/init``) or its runtime soul can be replaced; never keep
            # answering from a stale parent when the current one is known.
            if parent_soul is None:
                parent_soul = self._ask_bridge.parent_soul
            self._ask_bridge.rebind(self._session, parent_soul)
        return {BRIDGE_CUSTOM_DATA_KEY: self._ask_bridge}

    def _refresh_reused_ask_bridge(self, session: Any) -> None:
        """Re-point a resumed child's bridge at the current parent tool's state.

        ``Ask`` captured the bridge object when the child toolset was built, so
        mutating that shared bridge is enough to update an already-resumed
        session after an SDK auto-restart or a temporary ``/init`` parent soul.
        Supervisor bridges are not ours and are left untouched.
        """
        session_data = getattr(session, "custom_data", None)
        if not isinstance(session_data, dict):
            return
        from kimi_cli.tools.ask import BRIDGE_CUSTOM_DATA_KEY, MainAgentAskBridge

        bridge = session_data.get(BRIDGE_CUSTOM_DATA_KEY)
        if not isinstance(bridge, MainAgentAskBridge):
            return
        parent_soul = _parent_soul_from(self._session, self._runtime)
        if parent_soul is None:
            parent_soul = bridge.parent_soul
        bridge.rebind(self._session, parent_soul)
        if self._ask_bridge is None:
            self._ask_bridge = bridge

    async def _inherit_parent_context(self, target_session_id: str) -> None:
        """Copy the parent session's context into *target_session_id*.

        Mirrors the CLI ``/store`` / ``/load`` commands
        (``src/kimix/cli_impl/commands.py``): the parent session directory is
        copied to the new sub-agent session id with
        ``kimi_cli.session.Session.copy`` — the same primitive ``/store`` uses
        to save a snapshot under a name and ``/load`` uses to load a snapshot
        into a fresh session — and the sub-agent session is then resumed from
        that copy.

        Unlike the CLI commands, the parent session is *not* released before
        copying: the parent agent's loop is still running (this tool call is
        part of its current turn), so its resources must stay intact. The
        parent's JSONL appends are flushed before returning.  The copy is
        finalized from valid records, so a concurrent writer can contribute at
        most an ignored incomplete trailing record to the new child.

        Raises:
            ValueError: If the parent session cannot be copied (no session id
                / work dir, or a session with the target id already exists).
        """
        parent_id = _cli_session_id(self._session)
        work_dir = _session_work_dir(self._session)
        if not parent_id:
            raise ValueError(
                'Cannot inherit parent context: parent session has no id'
            )
        if work_dir is None:
            raise ValueError(
                'Cannot inherit parent context: parent session has no work dir'
            )
        await Session.copy(work_dir, parent_id, target_session_id)

    async def _reset_inherited_system_prompt(self, session: Any) -> None:
        """Replace the inherited parent system prompt with the sub-agent's.

        The copied session directory carries the parent's persisted system
        prompt, which the soul adopts on resume
        (``agent.system_prompt_cached``). Reset it so the sub-agent runs with
        its own (TrivialSubAgent) system prompt instead of the parent's, which
        would describe the parent's toolset and role.

        Best-effort: silently skips when the soul internals are unavailable or
        rendering the prompt fails.
        """
        cli = getattr(session, '_cli', None)
        soul = getattr(cli, 'soul', None)
        agent = getattr(soul, 'agent', None)
        context = getattr(soul, 'context', None)
        if agent is None or context is None:
            return
        try:
            agent.system_prompt_cached = None
            prompt = agent.get_system_prompt()
            if prompt:
                await context.write_system_prompt(prompt)
        except Exception:
            return

    def _register_agent_sessions(
        self, child_session: Any, child_session_id: str
    ) -> None:
        """Register the parent and child SDK sessions for agent bookkeeping.

        The parent is registered under its own id so the store and the close
        hooks can resolve it; the child is recorded as belonging to the parent
        session so that closing/destroying the parent tears the child down with
        it.
        """
        parent_id = _cli_session_id(self._session)
        scope = _parent_scope(self._session)
        parent_sdk = _sdk_session_by_id(parent_id)
        if parent_id and parent_sdk is not None:
            _register_agent_session(parent_id, parent_sdk)
        if child_session_id:
            _register_agent_session(child_session_id, child_session, scope)
            _register_child_session(parent_id, child_session_id)

    async def _update_store(
        self,
        params: SubAgentParams,
        session: Any,
        session_id: str,
        is_reused: bool,
        turns: list[ConversationTurn],
    ) -> None:
        from kimix.utils import close_session_async

        store = _get_store(self._session)
        scope = _parent_scope(self._session)
        if params.close_session:
            await close_session_async(session)
            store.close(session_id)
            _unregister_entry(session_id)
            _unregister_agent_session(session_id, scope)
            _forget_child_session(session_id, scope)
        else:
            existing = store.get(session_id)
            if existing is not None and existing.session is not session:
                # The id was closed (e.g. ``interrupt_agent``) and resumed
                # while this run was still finishing: a newer run owns the
                # store entry now.  Re-putting this (possibly closed) session
                # would clobber the newer entry and could hand a dead session
                # to a later resume — drop the stale update instead.
                return
            if existing is None:
                if store.was_closed(session_id):
                    # The session was closed externally (interrupt_agent)
                    # while this run was still finishing.  Re-putting the
                    # entry here would resurrect the dead session, listed as
                    # completed/active, contradicting the close.
                    return
                await store.evict_lru_if_needed()
            created_at = existing.created_at if existing else time.time()
            entry = AgentSessionEntry(
                session=session,
                session_id=session_id,
                created_at=created_at,
                last_accessed=time.time(),
                conversation_history=turns,
                total_turns=len(turns),
                is_active=True,
                # A finished run is "completed".
                state="completed",
                name=params.name,
            )
            store.put(entry)
            _register_entry(session_id, entry)


class AgentListParams(BaseModel):
    """Parameters for ``list_agents`` — the tool takes no arguments.

    Kept as an (empty) model because ``CallableTool2`` requires a params type;
    the tool always lists every active subagent session of the current session.
    """


class AgentList(CallableTool2):
    name: str = "list_agents"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "List open subagent sessions for this session."
    description: str = (
        "List the subagents of this session that are still open, by durable id and "
        "label. Lists running subagents and completed ones kept with "
        "`close_session: false`; each reports name, session_id, created_at, "
        "last_accessed, total_turns, state, is_active. Interrupted/closed sessions "
        "are removed. Listed children stay resumable via subagent(name=..., ...)."
    )
    params: type[BaseModel] = AgentListParams

    def __init__(self, session: Session, config: Config | None = None):
        super().__init__()
        _skip_if_subagent_disabled(session, config)
        self._session = session

    async def __call__(self, params: AgentListParams) -> ToolReturnValue:
        store = _get_store(self._session)
        sessions = store.list_active()
        output = orjson.dumps(sessions, option=orjson.OPT_INDENT_2)
        return ToolOk(output=output, brief="Listed active subagents")


class AgentCloseParams(BaseModel):
    model_config = {"populate_by_name": True}

    agent_id: str = Field(
        validation_alias=AliasChoices("agent_id", "session", "session_id"),
        description=(
            "The agent id of the running agent to interrupt. "
            + accepts_alias_text("agent_id", "session", "session_id", word=False)
        ),
    )


class AgentClose(CallableTool2):
    name: str = "interrupt_agent"
    description: str = (
        "Request cancellation of a running subagent's current turn by its agent id. "
        "Works for direct or deeper agents; stops only its current turn (its own "
        "subagents keep running) and closes/removes its session. Returns once "
        "accepted. Closing an already-finished agent discards a session kept open "
        "with `close_session: false`."
    )
    params: type[BaseModel] = AgentCloseParams

    def __init__(self, session: Session, config: Config | None = None):
        super().__init__()
        _skip_if_subagent_disabled(session, config)
        self._session = session

    async def __call__(self, params: AgentCloseParams) -> ToolReturnValue:
        from kimix.utils import close_session_async

        store = _get_store(self._session)
        scope = _parent_scope(self._session)
        entry = store.get(params.agent_id)
        if entry is None:
            entry = store.get_by_name(params.agent_id)
        if entry is None:
            return ToolError(
                output="",
                message="Session not found",
                brief="Session not found",
            )
        session_id = entry.session_id
        await close_session_async(entry.session)
        store.close(session_id)
        _unregister_entry(session_id)
        _unregister_agent_session(session_id, scope)
        _forget_child_session(session_id, scope)
        return ToolOk(
            output=f"Session {params.agent_id} closed.",
            brief="Session closed",
        )


# ---------------------------------------------------------------------------
# History formatting helpers.
#
# Split out of `Agent._format_history` so the method stays under the G1
# cyclomatic-complexity threshold of 12 (finding F-19).  Pure functions of their
# arguments; no state is read.
# ---------------------------------------------------------------------------

_ROLE_ICONS = {"user": "👤", "assistant": "🤖", "tool": "🔧", "error": "❌", "system": "⚙️"}


def _history_as_json(turns: list[ConversationTurn]) -> list[dict[str, Any]]:
    """Return the raw turn models."""
    return [turn.model_dump() for turn in turns]


def _history_as_markdown(turns: list[ConversationTurn]) -> str:
    """Render the turns as a markdown transcript."""
    lines: list[str] = []
    for i, turn in enumerate(turns):
        icon = _ROLE_ICONS.get(turn.role, "?")
        label = turn.metadata.get("type", turn.role) if turn.metadata else turn.role
        lines.append(f"### Turn {i + 1}: {icon} {label}")
        content = turn.content if isinstance(turn.content, str) else str(turn.content)
        lines.append(content)
        lines.append("")
    return "\n".join(lines)


def _history_as_summary(turns: list[ConversationTurn]) -> str:
    """Return the one-line tool-call / text-response summary."""

    def _count(kind: str) -> int:
        return sum(
            1 for t in turns if t.metadata and t.metadata.get("type") == kind
        )

    text_turns = [t for t in turns if _is_text_turn(t)]
    total_chars = sum(len(str(t.content)) for t in text_turns)
    return (
        f"Sub-agent made {_count('tool_call')} tool call(s) with "
        f"{_count('tool_result')} result(s), and produced {len(text_turns)} text "
        f"response(s) ({total_chars} total characters)."
    )


def _is_text_turn(turn: ConversationTurn) -> bool:
    """True for an assistant turn carrying text content."""
    if turn.role != "assistant" or not turn.metadata:
        return False
    return turn.metadata.get("type") == "text"
