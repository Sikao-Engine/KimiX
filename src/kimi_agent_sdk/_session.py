from __future__ import annotations

import asyncio
import enum
import inspect
import logging
import threading
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kaos.path import KaosPath
from kimi_cli.app import KimiCLI
from kimi_cli.config import Config
from kimi_cli.llm import LLM, LoopDetectedError
from kimi_cli.safety_check import sanitize_for_tokenizer
from kimi_cli.session import KIMIX_CACHE_DIR_NAME, Session as CliSession
from kimi_cli.soul import SessionRestartRequired, StatusSnapshot
from kimi_cli.soul.error_log import (
    PHASE_NON_RESTARTABLE,
    PHASE_RESTART_EXHAUSTED,
    PHASE_SESSION_RESTART,
)
from kimi_cli.wire.types import ContentPart, TextPart, ThinkPart, WireMessage
from kosong.chat_provider import APIStatusError, ChatProvider

from kimi_agent_sdk._exception import SessionStateError

logger = logging.getLogger(__name__)

_prompt_semaphore = asyncio.Semaphore(5)


async def _finalize_soul_memories(soul: Any, *, timeout: float = 4.0) -> None:
    """Run SessionEnd memory extraction before closing/restarting a soul.

    Failure-isolated: a fake/stub soul or an unavailable memory store is a
    no-op, and no exception escapes into the teardown path.
    """
    if soul is None:
        return
    try:
        from kimi_cli.memory.lifecycle import finalize_session_memories

        await finalize_session_memories(soul, timeout=timeout)
    except Exception:
        pass

# Status codes that justify an automatic session restart: transient server or
# rate-limit failures where retrying with a fresh provider may succeed.
_RESTARTABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})


def _is_restartable_error(original_error: BaseException | None) -> bool:
    """Decide whether a ``SessionRestartRequired`` warrants an auto-restart.

    Deterministic client errors (e.g. 400 "invalid request") re-send the exact
    same (already sanitized) history and will fail identically every time, so
    restarting only burns the restart budget and delays the real error.
    Restart only for transient failures: connection/timeout errors and
    retryable HTTP statuses.
    """
    if original_error is None:
        # No original error attached (e.g. recovery/compaction failure) —
        # keep the traditional restart behavior.
        return True
    if isinstance(original_error, LoopDetectedError):
        # Provider-side infinite repetition loop: restarting re-sends the
        # same context to the same buggy model. Stop the session instead.
        return False
    if isinstance(original_error, APIStatusError):
        if original_error.status_code in _RESTARTABLE_STATUS_CODES:
            return True
        # A throttling payload may arrive with a non-429 status (some gateways
        # answer 400/403/500 with ``{"code": "Throttling", ...}``). The soul
        # already retried it, so restarting on a fresh provider is the right
        # next step rather than surfacing a transient failure to the user.
        # Imported lazily to keep the SDK import graph free of kimisoul.
        from kimi_cli.soul.kimisoul import is_rate_limit_error

        return is_rate_limit_error(original_error)
    # Connection errors, timeouts, and other transient failures: restart.
    return True


def _record_restart_error(
    cli: KimiCLI | None,
    *,
    phase: str,
    error: BaseException | None,
    reason: str | None = None,
    restart_attempt: int | None = None,
    max_restarts: int | None = None,
    restartable: bool | None = None,
) -> Path | None:
    """Record a comprehensive session-state snapshot for a restart failure.

    Writes ``<work dir>/.kimix_cache/error_log/<snapshot>.json`` via
    :func:`kimi_cli.soul.error_log.record_session_error` — a debug-only,
    observability concern, so every failure here is swallowed and never
    breaks the restart path itself.
    """
    try:
        from kimi_cli.soul.error_log import record_session_error

        return record_session_error(
            phase=phase,
            error=error,
            reason=reason,
            soul=getattr(cli, "soul", None),
            session=getattr(cli, "session", None),
            restart_attempt=restart_attempt,
            max_restarts=max_restarts,
            restartable=restartable,
        )
    except Exception:
        logger.exception("Failed to record session restart error snapshot")
        return None

if TYPE_CHECKING:
    from kimi_agent_sdk import MCPConfig
    from kimi_agent_sdk._server_process import ServerProcess


class ExportFormat(enum.Enum):
    """Format for session export."""

    Markdown = "markdown"
    """Export as a human-readable Markdown file."""

    Jsonl = "jsonl"
    """Export as a JSON Lines file (machine-readable)."""


def _ensure_type(name: str, value: object, expected: type) -> None:
    if not isinstance(value, expected):
        raise TypeError(f"{name} must be {expected.__name__}, got {type(value).__name__}")


def _resolve_skills_dirs(
    skills_dir: KaosPath | None,
    skills_dirs: list[KaosPath] | None,
) -> list[KaosPath] | None:
    resolved: list[KaosPath] = []

    if skills_dir is not None:
        _ensure_type("skills_dir", skills_dir, KaosPath)
        resolved.append(skills_dir)

    if skills_dirs is not None:
        _ensure_type("skills_dirs", skills_dirs, list)
        for idx, item in enumerate(skills_dirs):
            _ensure_type(f"skills_dirs[{idx}]", item, KaosPath)
        resolved.extend(skills_dirs)

    return resolved or None


def _cli_session_dir(cli_session: Any) -> Path | None:
    """Directory of *cli_session* **without** creating it (``None`` if unknown).

    ``CliSession.dir`` is a property that *creates* the directory
    (``mkdir(parents=True, exist_ok=True)``), so it must never be used to check
    whether a deletion succeeded — probing it would resurrect the directory that
    was just removed.  ``CliSession._sessions_root`` is what
    ``CliSession.delete``/``delete_sync`` resolve the root with (it honours the
    SDK's ``<work dir>/.kimix_cache`` override).
    """
    if cli_session is None:
        return None
    session_id = getattr(cli_session, "id", None)
    if not session_id:
        return None
    root = getattr(cli_session, "_sessions_root", None)
    if root is not None:
        return Path(root) / str(session_id)
    work_dir = getattr(cli_session, "work_dir", None)
    if work_dir is None:
        return None
    return _sdk_sessions_dir(work_dir) / str(session_id)


def _sdk_sessions_dir(work_dir: KaosPath) -> Path:
    """Resolve the SDK session cache root: ``<work dir>/.kimix_cache``.

    Sessions created or resumed through the SDK are stored inside the work
    directory itself — ``<work dir>/.kimix_cache/<session id>`` — instead of
    the hashed share-dir location under ``~/.kimi``, so they live next to the
    project they belong to.
    """
    canonical = getattr(work_dir, "canonical", None)
    if callable(canonical):
        work_dir = canonical()
    return Path(str(work_dir)) / KIMIX_CACHE_DIR_NAME


def _make_custom_config(
    config_json: dict[str, Any] | None,
    config: Config | Path | None = None,
) -> dict[str, Any]:
    """Build the session's ``custom_config`` from its explicit configuration.

    The config dict is parsed by the caller (see
    :func:`kimix.utils.config.load_config_json`) and wrapped under the
    ``config_json`` key, matching the shape tools expect.  A typed ``Config``
    supplies defaults for session-scoped tool options without mutating the
    caller's cached JSON dictionary.
    """
    resolved = config_json if isinstance(config_json, dict) else {}
    if isinstance(config, Config) and "subagent" not in resolved:
        resolved = {**resolved, "subagent": config.subagent}
    return {"config_json": resolved}


async def _start_configured_servers(
    session: Session,
    work_dir: KaosPath,
    config_json: dict[str, Any] | None,
) -> None:
    """Start the nested sub-process servers declared under the ``server`` key.

    Reads ``config_json["server"]`` (the raw ``.kimix/config.json`` value),
    spawns each entry via :func:`kimi_agent_sdk._server_process.start_server_processes`,
    and stores the resulting :class:`~kimi_agent_sdk._server_process.ServerProcess`
    list on the session.  Never raises: server management must not break
    session creation/resume.
    """
    try:
        servers_cfg = (config_json or {}).get("server") if isinstance(config_json, dict) else None
        if not servers_cfg:
            return
        from kimi_agent_sdk._server_process import start_server_processes

        canonical = getattr(work_dir, "canonical", None)
        wd = Path(str(canonical() if callable(canonical) else work_dir))
        # Pass the session's own list as the live ``out`` buffer: servers are
        # attached as they spawn, so even a cancellation mid-startup leaves
        # every child reachable by close()/close_sync (and
        # start_server_processes itself terminates them before re-raising).
        live = getattr(session, "_server_processes", None)
        if not isinstance(live, list):
            live = []
        session._server_processes = live
        # Derive the session id for <session_id> placeholder substitution in
        # server commands. Prefer the public property, fall back to the CLI
        # session; any failure just means "no id" (placeholders become
        # "default").
        sid: Any = None
        try:
            sid = session.id if hasattr(session, "id") else None
            if sid is None:
                cli = getattr(session, "_cli", None)
                inner = getattr(cli, "session", None)
                sid = getattr(inner, "id", None)
        except Exception:
            sid = None
        session._server_processes = await start_server_processes(
            wd, servers_cfg, out=live, session_id=str(sid) if sid else None
        )
    except Exception:
        logger.exception("Failed to start nested sub-process servers from config")


from kimi_cli.soul.context_records import ExportedContext  # noqa: E402, F401


class Session:
    """
    Kimi Agent session with low-level control.

    Use this class when you need full access to Wire messages, manual approval
    handling, or session persistence across prompts.
    """

    def __init__(self, cli: KimiCLI) -> None:
        self._cli = cli
        self._cancel_event: asyncio.Event | None = None
        self._closed = False
        # True when the most recent prompt() stream finished normally (remote
        # server completed the turn); False while a stream is running or when it
        # was interrupted (cancel / restart / error).
        self._done: bool = False
        # True when the last run was aborted because the LLM provider entered
        # an infinite repetition loop in its reasoning/text output.
        self._loop_stopped: bool = False
        self._create_kwargs: dict[str, Any] = {}
        self._tmp_data: dict[str, Any] = {}
        self._anonymous = False
        self._shutdown_cleanup: Any = None
        # Nested sub-process servers started from the ``server`` key of
        # ``.kimix/config.json`` (see kimi_agent_sdk._server_process).
        self._server_processes: list = []

    def _register_shutdown_cleanup(self) -> None:
        """Register process-shutdown cleanup for an anonymous session.

        When Ctrl+C interrupts a prompt, its event-loop task may remain
        suspended and ``Session.__del__`` may never run.  The early shutdown
        callback synchronously releases retained JSONL handles and then deletes
        an anonymous session directory.
        """
        if not self._anonymous or self._shutdown_cleanup is not None:
            return
        register = getattr(threading, "_register_atexit", None)
        if register is None:
            # Very old Python without threading._register_atexit: fall back to
            # the best-effort __del__ path only.
            return
        cleanup: Any = _build_shutdown_cleanup(self)
        self._shutdown_cleanup = cleanup
        try:
            register(cleanup)
        except Exception:
            self._shutdown_cleanup = None

    def _close_storage_sync(self) -> None:
        """Stop the soul's storage backends synchronously (best-effort).

        Closes retained context/history JSONL handles without touching the
        session directory; used by the destructor paths and
        by :meth:`close_sync` for sessions whose files must survive.
        Never raises.
        """
        cli = getattr(self, "_cli", None)
        if cli is None:
            return
        soul = getattr(cli, "soul", None)
        if soul is not None:
            context = getattr(soul, "_context", None)
            close_sync = getattr(context, "close_sync", None)
            if close_sync is not None:
                try:
                    close_sync()
                except Exception:
                    pass
            # Release history.jsonl before synchronous session-dir removal.
            history_index = getattr(soul, "_history_index", None)
            close_index = getattr(history_index, "close", None)
            if close_index is not None:
                try:
                    close_index()
                except Exception:
                    pass

    def _delete_sync_best_effort(self) -> None:
        """Synchronously close the soul's storage backend and delete the session dir.

        Never raises: this runs from ``__del__`` and the process-shutdown
        callback where an exception would only be printed and ignored anyway.
        Synchronous JSONL close prevents an open context handle from making
        ``shutil.rmtree`` leave an anonymous directory behind on Windows.
        """
        cli = getattr(self, "_cli", None)
        if cli is None:
            return
        self._close_storage_sync()
        try:
            cli.session.delete_sync()
        except Exception:
            pass

    def close_sync(self) -> None:
        """Best-effort *synchronous* close of the session.

        The awaiting-free counterpart of :meth:`close`, for destructor and
        shutdown paths where no event loop can be used — including a parent
        session cascading the teardown to the sub-agent sessions it spawned.
        Anonymous sessions lose their directory (same rule as :meth:`close`),
        named ones only have their storage released.  Never raises.
        """
        try:
            if getattr(self, "_closed", False) and not self._session_dir_exists():
                return
            self._closed = True
            cancel_event = getattr(self, "_cancel_event", None)
            if cancel_event is not None:
                try:
                    cancel_event.set()
                except Exception:
                    pass
            # Stop the nested sub-process servers (sync variant for the
            # no-event-loop path); never allowed to skip the storage cleanup.
            try:
                from kimi_agent_sdk._server_process import stop_server_processes_sync

                stop_server_processes_sync(getattr(self, "_server_processes", None))
            except Exception:
                logger.exception("Failed to stop server processes synchronously")
            if getattr(self, "_anonymous", False):
                self._delete_sync_best_effort()
            else:
                self._close_storage_sync()
        except Exception:
            # Teardown helper: never raise (called from __del__/shutdown paths).
            pass

    async def clear(self, **custom_arguments) -> None:
        """Clear the session by removing the context file and re-creating the CLI.

        This cancels any ongoing prompt, cleans up tool resources, deletes the
        session's ``context.jsonl`` file, and
        re-creates the underlying CLI with the same session ID and original
        creation parameters.

        Raises:
            SessionStateError: When the session is closed.
        """
        self._tmp_data.clear()
        if self._closed:
            return
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._done = False  # a cleared session has no completed work
        await self._cleanup_tools()
        await self._close_chat_provider()
        # Close retained context/history JSONL handles before deleting files;
        # Windows otherwise rejects removal with PermissionError.
        soul = getattr(self._cli, "soul", None)
        if soul is not None:
            try:
                await soul.close()
            except Exception:
                pass

        work_dir = self._cli.session.work_dir
        session_id = self._cli.session.id
        context_file = self._cli.session.context_file
        if context_file.exists():
            context_file.unlink()
        # Clear persisted tool state (e.g. todos) and wire history
        session_dir = self._cli.session.dir
        state_file = session_dir / "state.json"
        if state_file.exists():
            state_file.unlink()
        wire_file = self._cli.session.wire_file.path
        if wire_file.exists():
            wire_file.unlink()

        # Clear custom data from the old session
        self._cli.session.custom_data.clear()

        cli_session = await CliSession.create(
            work_dir, session_id, _sessions_dir=_sdk_sessions_dir(work_dir)
        )
        kwargs = self._create_kwargs.copy()
        kwargs.pop("resumed", None)
        kwargs.update(custom_arguments)
        self._cli = await KimiCLI.create(cli_session, **kwargs)
        self._cancel_event = None
        self._closed = False

    async def _restart(self, **custom_arguments) -> None:
        """Restart the session while preserving context, state and wire history.

        This is used by :meth:`prompt` when a transient error (e.g. a persistent
        5xx or connection failure) forces a session restart. Unlike
        :meth:`clear`, it does not delete the context file, ``state.json`` or
        ``wire.jsonl``; instead it reloads the existing session so the new
        KimiCLI can restore the previous conversation and resume from where the
        failure occurred.
        """
        self._tmp_data.clear()
        if self._closed:
            return
        if self._cancel_event is not None:
            self._cancel_event.set()
        await self._cleanup_tools()
        await self._close_chat_provider()
        # Close retained context/history JSONL handles before recreating the CLI.
        soul = getattr(self._cli, "soul", None)
        if soul is not None:
            await _finalize_soul_memories(soul, timeout=4.0)
            try:
                await soul.close()
            except Exception:
                pass

        work_dir = self._cli.session.work_dir
        session_id = self._cli.session.id
        old_custom_data = self._cli.session.custom_data.copy()
        old_custom_config = self._cli.session.custom_config.copy()

        # Reload the existing session so context/state/wire history are kept.
        sessions_dir = _sdk_sessions_dir(work_dir)
        cli_session = await CliSession.find(work_dir, session_id, _sessions_dir=sessions_dir)
        if cli_session is None:
            cli_session = await CliSession.create(
                work_dir, session_id, _sessions_dir=sessions_dir
            )

        # Preserve provider_dict/chat_provider overrides from the old session
        # (mirrors the logic in :meth:`rename`).
        custom_config = _make_custom_config(old_custom_config.get("config_json"))
        for key in ("provider_dict", "chat_provider"):
            if key in old_custom_config and key not in custom_config:
                custom_config[key] = old_custom_config[key]
        cli_session.custom_config = custom_config

        kwargs = self._create_kwargs.copy()
        kwargs.pop("resumed", None)
        kwargs.update(custom_arguments)
        self._cli = await KimiCLI.create(cli_session, resumed=True, **kwargs)
        self._cli.session.custom_data.update(old_custom_data)
        self._cancel_event = None
        self._closed = False

    async def rename(self, new_session_id: str) -> None:
        """Rename the session to a new session ID.

        This cancels any ongoing prompt, cleans up tool resources, renames the
        session directory, and resumes the session with the new session ID.
        If the session is closed or cannot be renamed, a new session is created
        with the given session ID.

        Args:
            new_session_id: The new session ID to rename to.
        """
        self._tmp_data.clear()
        work_dir = self._cli.session.work_dir
        sessions_dir = _sdk_sessions_dir(work_dir)
        old_session_id: str | None = None

        if not self._closed:
            if self._cancel_event is not None:
                self._cancel_event.set()
            await self._cleanup_tools()
            await self._close_chat_provider()
            # Close retained JSONL handles before renaming the session directory;
            # Windows otherwise rejects os.rename() with PermissionError.
            soul = getattr(self._cli, "soul", None)
            if soul is not None:
                try:
                    await soul.close()
                except Exception:
                    pass
            old_session_id = self._cli.session.id
            cli_session = await CliSession.rename(
                work_dir, old_session_id, new_session_id, _sessions_dir=sessions_dir
            )
        else:
            cli_session = None

        if cli_session is None:
            cli_session = await CliSession.create(
                work_dir, new_session_id, _sessions_dir=sessions_dir
            )

        # Preserve provider_dict from old session's custom_config for sub-agent spawning
        old_custom_config = self._cli.session.custom_config
        custom_config = _make_custom_config(old_custom_config.get("config_json"))
        if "provider_dict" in old_custom_config and "provider_dict" not in custom_config:
            custom_config["provider_dict"] = old_custom_config["provider_dict"]
        if "chat_provider" in old_custom_config and "chat_provider" not in custom_config:
            custom_config["chat_provider"] = old_custom_config["chat_provider"]
        cli_session.custom_config = custom_config

        kwargs = self._create_kwargs.copy()
        kwargs.pop("resumed", None)
        try:
            self._cli = await KimiCLI.create(cli_session, **kwargs)
        except Exception:
            # Rollback: attempt to rename the session directory back
            if old_session_id:
                try:
                    await CliSession.rename(
                        work_dir,
                        new_session_id,
                        old_session_id,
                        _sessions_dir=_sdk_sessions_dir(work_dir),
                    )
                except Exception:
                    pass
            raise
        self._cancel_event = None
        self._closed = False
        self._anonymous = new_session_id is None
        self._register_shutdown_cleanup()

    async def compact(self, *, custom_instruction: str = "") -> None:
        """Compact the session context.

        This summarizes older conversation history into a condensed form,
        reducing token usage while preserving recent messages and essential
        context.

        Args:
            custom_instruction: Optional user instruction to guide the
                compaction focus.

        Raises:
            SessionStateError: When the session is closed or already running.
            LLMNotSet: When the LLM is not set.
            ChatProviderError: When the chat provider returns an error.
        """
        self._tmp_data.clear()
        if self._closed:
            raise SessionStateError("Session is closed")
        if self._cancel_event is not None:
            raise SessionStateError("Session is already running")

        from kimi_cli.soul import _current_wire
        from kimi_cli.wire import Wire

        wire = Wire()
        token = _current_wire.set(wire)
        try:
            await self._cli.soul.compact_context(custom_instruction=custom_instruction)
        finally:
            _current_wire.reset(token)
            wire.shutdown()

    async def _cleanup_tools(self) -> None:
        """Clean up tool resources without marking the session closed."""
        toolset = getattr(self._cli.soul.agent, "toolset", None)
        cleanup = getattr(toolset, "cleanup", None)
        if cleanup is None:
            return
        result = cleanup()
        if inspect.isawaitable(result):
            await result

    async def _close_chat_provider(self) -> None:
        """Close the underlying LLM chat provider's HTTP client if available.

        This prevents the Anthropic SDK's ``AsyncHttpxClientWrapper.__del__``
        from scheduling an ``aclose()`` task after the event loop has already
        been torn down, which on Windows/Python 3.14 surfaces as a noisy
        ``RuntimeError: Event loop is closed`` task exception.
        """
        try:
            soul = getattr(self._cli, "soul", None)
            if soul is None:
                return
            runtime = getattr(soul, "_runtime", None)
            if runtime is None:
                return
            llm = getattr(runtime, "llm", None)
            if llm is None:
                return
            chat_provider = getattr(llm, "chat_provider", None)
            if chat_provider is None:
                return
            aclose = getattr(chat_provider, "aclose", None)
            if aclose is None:
                return
            await aclose()
        except RuntimeError as exc:
            # Transports bound to a now-closed ProactorEventLoop (Windows
            # Python 3.14) raise RuntimeError('Event loop is closed').  The OS
            # will reclaim the socket, so swallow it silently.
            if "Event loop is closed" not in str(exc):
                raise
        except Exception:
            # Best-effort cleanup; never let provider close failures escape.
            pass

    @staticmethod
    async def create(
        work_dir: KaosPath | None = None,
        *,
        # Basic configuration
        session_id: str | None = None,
        config: Config | Path | None = None,
        model: str | None = None,
        thinking: bool = False,
        # Run mode
        yolo: bool = False,
        plan_mode: bool = False,
        # Extensions
        agent_file: Path | None = None,
        mcp_configs: list[MCPConfig] | list[dict[str, Any]] | None = None,
        skills_dir: KaosPath | None = None,
        skills_dirs: list[KaosPath] | None = None,
        anonymous: bool = False,
        # Loop control
        max_steps_per_turn: int | None = None,
        max_retries_per_step: int | None = None,
        # Custom config
        config_json: dict[str, Any] | None = None,
        **custom_arguments,  # Add by maxwell
    ) -> Session:
        """
        Create a new Session instance.

        Args:
            work_dir: Working directory (KaosPath). Defaults to current directory.
            session_id: Custom session ID (optional).
            config: Configuration object or path to a config file.
            model: Model name, e.g. "kimi".
            thinking: Whether to enable thinking mode (requires model support).
            yolo: Automatically approve all approval requests.
            agent_file: Agent specification file path.
            mcp_configs: MCP server configurations. Each entry is a ``fastmcp.mcp_config.MCPConfig``
                or an equivalent dict with an ``mcpServers`` mapping. Supports stdio, HTTP, and
                OAuth-enabled servers. Tools are loaded into the agent toolset; resources and
                prompts are discovered for status reporting.
            skills_dir: Single skills directory (KaosPath). Preserved for SDK compatibility.
            skills_dirs: Multiple skills directories (KaosPath list) for newer kimi-cli.
            max_steps_per_turn: Maximum number of steps in one turn.
            max_retries_per_step: Maximum number of retries per step.
            config_json: Parsed ``.kimix/config.json`` dict provided explicitly by
                the caller (parsed once, e.g. via ``kimix.utils.config.load_config_json``).

        Returns:
            Session: A new Session instance.

        Raises:
            FileNotFoundError: When the agent file is not found.
            ConfigError(KimiCLIException, ValueError): When the configuration is invalid.
            AgentSpecError(KimiCLIException, ValueError): When the agent specification is invalid.
            InvalidToolError(KimiCLIException, ValueError): When any tool cannot be loaded.
            MCPConfigError(KimiCLIException, ValueError): When any MCP configuration is invalid.
            MCPRuntimeError(KimiCLIException, RuntimeError): When any MCP server cannot be
                connected.
        """
        if work_dir is None:
            work_dir_path = KaosPath.cwd()
        else:
            _ensure_type("work_dir", work_dir, KaosPath)
            work_dir_path = work_dir
        resolved_skills_dirs = _resolve_skills_dirs(skills_dir, skills_dirs)
        cli_session = await CliSession.create(
            work_dir_path, session_id, _sessions_dir=_sdk_sessions_dir(work_dir_path)
        )
        custom_config = _make_custom_config(config_json, config)
        cli_session.custom_config = custom_config
        llm: LLM | None = None
        chat_provider: ChatProvider | None = custom_arguments.pop("chat_provider", None)
        if chat_provider is not None:
            llm = LLM(chat_provider, 0, set())
        from kimi_cli.utils import startup_profile

        with startup_profile.span("KimiCLI.create"):
            cli = await KimiCLI.create(
                cli_session,
                config=config,
                model_name=model,
                thinking=thinking,
                llm=llm,
                yolo=yolo,
                plan_mode=plan_mode,
                agent_file=agent_file,
                mcp_configs=mcp_configs,
                skills_dirs=resolved_skills_dirs,
                max_steps_per_turn=max_steps_per_turn,
                max_retries_per_step=max_retries_per_step,
                **custom_arguments,
            )
        session = Session(cli)
        session._anonymous = anonymous if anonymous else session_id is None
        session._register_shutdown_cleanup()
        session_dir = cli.session.dir
        state_file = session_dir / "state.json"
        if state_file.exists():
            state_file.unlink()
        session._create_kwargs = {
            "config": config,
            "model_name": model,
            "thinking": thinking,
            "llm": llm,
            "yolo": yolo,
            "plan_mode": plan_mode,
            "agent_file": agent_file,
            "mcp_configs": mcp_configs,
            "skills_dirs": resolved_skills_dirs,
            "max_steps_per_turn": max_steps_per_turn,
            "max_retries_per_step": max_retries_per_step,
        }
        session._create_kwargs.update(custom_arguments)
        with startup_profile.span("start_configured_servers"):
            await _start_configured_servers(session, work_dir_path, config_json)
        return session

    @staticmethod
    async def resume(
        work_dir: KaosPath,
        session_id: str | None = None,
        *,
        # Basic configuration
        config: Config | Path | None = None,
        model: str | None = None,
        thinking: bool = False,
        # Run mode
        yolo: bool = False,
        plan_mode: bool = False,
        # Extensions
        agent_file: Path | None = None,
        mcp_configs: list[MCPConfig] | list[dict[str, Any]] | None = None,
        skills_dir: KaosPath | None = None,
        skills_dirs: list[KaosPath] | None = None,
        anonymous: bool = False,
        # Loop control
        max_steps_per_turn: int | None = None,
        max_retries_per_step: int | None = None,
        # Custom config
        config_json: dict[str, Any] | None = None,
        **custom_arguments,  # Add by maxwell
    ) -> Session | None:
        """
        Resume an existing session.

        Args:
            work_dir: Working directory to resume from (KaosPath).
            session_id: Session ID to resume. If None, resumes the most recent session.
            config: Configuration object or path to a config file.
            model: Model name, e.g. "kimi".
            thinking: Whether to enable thinking mode (requires model support).
            yolo: Automatically approve all approval requests.
            agent_file: Agent specification file path.
            mcp_configs: MCP server configurations. Each entry is a ``fastmcp.mcp_config.MCPConfig``
                or an equivalent dict with an ``mcpServers`` mapping. Supports stdio, HTTP, and
                OAuth-enabled servers. Tools are loaded into the agent toolset; resources and
                prompts are discovered for status reporting.
            skills_dirs: Skills directories (KaosPath or list of KaosPath).
            skills_dir: Single skills directory (KaosPath). Preserved for SDK compatibility.
            skills_dirs: Multiple skills directories (KaosPath list) for newer kimi-cli.
            max_steps_per_turn: Maximum number of steps in one turn.
            max_retries_per_step: Maximum number of retries per step.
            config_json: Parsed ``.kimix/config.json`` dict provided explicitly by
                the caller (parsed once, e.g. via ``kimix.utils.config.load_config_json``).

        Returns:
            Session | None: The resumed session, or None if not found.

        Raises:
            FileNotFoundError: When the agent file is not found.
            ConfigError(KimiCLIException, ValueError): When the configuration is invalid.
            AgentSpecError(KimiCLIException, ValueError): When the agent specification is invalid.
            InvalidToolError(KimiCLIException, ValueError): When any tool cannot be loaded.
            MCPConfigError(KimiCLIException, ValueError): When any MCP configuration is invalid.
            MCPRuntimeError(KimiCLIException, RuntimeError): When any MCP server cannot be
                connected.
        """
        _ensure_type("work_dir", work_dir, KaosPath)
        resolved_skills_dirs = _resolve_skills_dirs(skills_dir, skills_dirs)
        sessions_dir = _sdk_sessions_dir(work_dir)
        if session_id is None:
            cli_session = await CliSession.continue_(work_dir, _sessions_dir=sessions_dir)
        else:
            cli_session = await CliSession.find(work_dir, session_id, _sessions_dir=sessions_dir)
        if cli_session is None:
            return None
        custom_config = _make_custom_config(config_json, config)
        cli_session.custom_config = custom_config
        llm: LLM | None = None
        chat_provider: ChatProvider | None = custom_arguments.pop("chat_provider", None)
        if chat_provider is not None:
            llm = LLM(chat_provider, 0, set())
        from kimi_cli.utils import startup_profile

        with startup_profile.span("KimiCLI.create"):
            cli = await KimiCLI.create(
                cli_session,
                config=config,
                model_name=model,
                thinking=thinking,
                llm=llm,
                yolo=yolo,
                plan_mode=plan_mode,
                agent_file=agent_file,
                mcp_configs=mcp_configs,
                skills_dirs=resolved_skills_dirs,
                max_steps_per_turn=max_steps_per_turn,
                max_retries_per_step=max_retries_per_step,
                **custom_arguments,
            )
        session = Session(cli)
        session._anonymous = anonymous if anonymous else session_id is None
        session._register_shutdown_cleanup()
        # Phase 5 B5: validate persisted filesystem checkpoint manifests so a
        # resumed session only reports usable checkpoints (failure-isolated).
        try:
            from kimi_cli.soul.fs_checkpoint import validate_checkpoint_store

            session_dir = getattr(getattr(cli, "session", None), "dir", None)
            if session_dir is not None:
                valid_checkpoints = await asyncio.to_thread(
                    validate_checkpoint_store, session_dir
                )
                cli.session.custom_data["_valid_checkpoints"] = valid_checkpoints
        except Exception:
            pass
        session._create_kwargs = {
            "config": config,
            "model_name": model,
            "thinking": thinking,
            "llm": llm,
            "yolo": yolo,
            "plan_mode": plan_mode,
            "agent_file": agent_file,
            "mcp_configs": mcp_configs,
            "skills_dirs": resolved_skills_dirs,
            "max_steps_per_turn": max_steps_per_turn,
            "max_retries_per_step": max_retries_per_step,
        }
        session._create_kwargs.update(custom_arguments)
        await _start_configured_servers(session, work_dir, config_json)
        return session

    @property
    def id(self) -> str:
        """Session ID."""
        return self._cli.session.id

    @property
    def model_name(self) -> str:
        """Name of the current model."""
        return self._cli.soul.model_name

    @property
    def status(self) -> StatusSnapshot:
        """Current status snapshot (context usage, yolo state, etc.)."""
        return self._cli.soul.status

    @property
    def loop_stopped(self) -> bool:
        """Whether the most recent run was stopped by LLM loop detection."""
        return self._loop_stopped

    def get_custom_data(self) -> dict[str, Any] | None:
        # Return the custom data dictionary from the underlying CLI session. Always reset in 'clear'
        if self._cli is not None and self._cli.session is not None:
            return self._cli.session.custom_data
        return None

    def get_custom_config(self) -> dict[str, Any] | None:
        # Return the custom data dictionary from the underlying CLI session.
        if self._cli is not None and self._cli.session is not None:
            return self._cli.session.custom_config
        return None

    def get_server_processes(self) -> list[ServerProcess]:
        """The nested sub-process servers started for this session.

        Empty when the config declares no ``server`` entries.  The returned
        list is the session's *internal live list* (not a copy): it grows
        while startup is in progress and must not be mutated by callers.
        Elements are :class:`kimi_agent_sdk._server_process.ServerProcess`
        instances; check their ``ready`` flag for per-server startup status.
        """
        return self._server_processes

    async def export(
        self,
        output_path: str | Path | None = None,
        format: ExportFormat = ExportFormat.Markdown,
    ) -> tuple[Path, int]:
        """Export current session context to a file.

        Args:
            output_path: Optional output file or directory path. If a directory,
                a default filename is generated. If not provided, the file is
                written to the session's work directory.
            format: Export format — ``ExportFormat.Markdown`` (default) for a
                human-readable markdown file, or ``ExportFormat.Jsonl`` for
                a JSON Lines file.  Internal messages (checkpoints, system
                reminders, notifications) are excluded in both formats.

        Returns:
            tuple[Path, int]: The output file path and the number of messages exported.

        Raises:
            SessionStateError: When the session is closed.
            ValueError: When there are no messages to export or writing fails.
        """
        self._tmp_data.clear()
        if self._closed:
            raise SessionStateError("Session is closed")

        import aiofiles
        import pendulum
        from kimi_cli.utils.export import build_export_jsonl, build_export_markdown

        soul = self._cli.soul
        session = self._cli.session

        history = list(soul.context.history)
        if not history:
            raise ValueError("No messages to export.")

        now = pendulum.now()
        short_id = session.id[:8]
        extension = "." + format.value
        default_name = f"kimi-export-{short_id}-{now.strftime('%Y%m%d-%H%M%S')}{extension}"

        # Resolve output path
        default_dir = Path(str(session.work_dir))
        if output_path:
            output = Path(output_path).expanduser()
            if not output.is_absolute():
                output = default_dir / output
            # If path ends with a separator or is an existing directory, treat as directory.
            # Compare the *string* form: ``output_path`` may be a Path, and a Path is
            # never equal to its own str (that made every Path look like a directory).
            path_str = str(output_path).rstrip("/\\")
            if str(output_path) != path_str or output.is_dir():
                output = output / default_name
        else:
            output = default_dir / default_name

        if format is ExportFormat.Jsonl:
            content = build_export_jsonl(
                session_id=session.id,
                work_dir=str(session.work_dir),
                history=history,
                token_count=soul.context.token_count,
                now=now,
            )
        else:
            content = build_export_markdown(
                session_id=session.id,
                work_dir=str(session.work_dir),
                history=history,
                token_count=soul.context.token_count,
                now=now,
            )

        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            async with aiofiles.open(output, "w", encoding="utf-8") as f:
                await f.write(content)
        except OSError as e:
            raise ValueError(f"Failed to write export file: {e}")

        return (output, len(history))

    async def prompt(
        self,
        user_input: str | list[ContentPart],
        *,
        merge_wire_messages: bool = False,
        max_restarts: int | None = None,
    ) -> AsyncGenerator[WireMessage, None]:
        """
        Send a prompt and get a WireMessage stream.

        Args:
            user_input: User input, can be plain text or a list of content parts.
            merge_wire_messages: Whether to merge consecutive Wire messages.
            max_restarts: Maximum number of automatic session restarts when step
                retries are exhausted (e.g. persistent 5xx, connection failures).
                Set to 0 to disable auto-restart. When None (default), the
                session's ``LoopControl.max_session_restarts`` is used (or 3
                when unavailable). An explicit caller value always wins.

        Yields:
            WireMessage: Wire messages, including ApprovalRequest.

        Raises:
            LLMNotSet: When the LLM is not set.
            LLMNotSupported: When the LLM does not have required capabilities.
            ChatProviderError: When the LLM provider returns an error.
            MaxStepsReached: When the maximum number of steps is reached.
            RunCancelled: When the run is cancelled by the cancel event.
            SessionStateError: When the session is closed or already running.

        Note:
            Callers must handle ApprovalRequest manually unless yolo=True.
        """
        self._tmp_data.clear()
        self._loop_stopped = False
        if isinstance(user_input, str):
            user_input = sanitize_for_tokenizer(user_input).strip()
            if not user_input:
                return
        elif isinstance(user_input, list):
            sanitized_parts: list[ContentPart] = []
            for part in user_input:
                if isinstance(part, TextPart):
                    cleaned = sanitize_for_tokenizer(part.text).strip()
                    if cleaned:
                        part.text = cleaned
                        sanitized_parts.append(part)
                elif isinstance(part, ThinkPart):
                    cleaned = sanitize_for_tokenizer(part.think).strip()
                    if cleaned:
                        part.think = cleaned
                        sanitized_parts.append(part)
                else:
                    sanitized_parts.append(part)
            user_input = sanitized_parts
            if not user_input:
                return
        if self._closed:
            raise SessionStateError("Session is closed")
        if self._cancel_event is not None:
            raise SessionStateError("Session is already running")

        # Only fall back to LoopControl when the caller did not pass an explicit
        # value: an explicit max_restarts=0/5 must be honored verbatim.
        if max_restarts is None:
            loop_control = getattr(
                getattr(getattr(self._cli, 'soul', None), '_loop_control', None),
                'max_session_restarts',
                None,
            )
            max_restarts = loop_control if loop_control is not None else 3
        if max_restarts < 0:
            max_restarts = 0

        restart_count = 0
        current_user_input = user_input

        while True:
            cancel_event = asyncio.Event()
            self._cancel_event = cancel_event
            self._done = False  # stream starting — last-run state no longer valid
            try:
                async with _prompt_semaphore:
                    async for msg in self._cli.run(
                        current_user_input,
                        cancel_event,
                        merge_wire_messages=merge_wire_messages,
                    ):
                        yield msg
                self._done = True  # remote server finished the stream (not interrupted)
                break  # success — exit the restart loop
            except LoopDetectedError:
                # Provider infinite repetition loop: stop the run immediately.
                # Never auto-restart, rotate accounts, or re-send the prompt.
                self._loop_stopped = True
                cancel_event.set()
                logger.warning("Session stopped: LLM provider repetition loop detected")
                raise
            except SessionRestartRequired as e:
                if isinstance(e.original_error, LoopDetectedError):
                    self._loop_stopped = True
                    cancel_event.set()
                    raise e.original_error from e
                if not _is_restartable_error(e.original_error):
                    # Deterministic client error (e.g. 400): restarting would
                    # re-send the identical request and fail the same way.
                    # Surface the original error immediately instead of
                    # burning the restart budget on phantom "Connection lost"
                    # retries.
                    logger.error(
                        "Session restart skipped for non-restartable error: %s",
                        e,
                    )
                    _record_restart_error(
                        self._cli,
                        phase=PHASE_NON_RESTARTABLE,
                        error=e,
                        reason=str(e),
                        restartable=False,
                        max_restarts=max_restarts,
                    )
                    if e.original_error:
                        raise e.original_error from e
                    raise
                restart_count += 1
                if restart_count > max_restarts:
                    logger.error(
                        "Session restart limit reached (%d/%d): %s",
                        restart_count - 1,
                        max_restarts,
                        e,
                    )
                    _record_restart_error(
                        self._cli,
                        phase=PHASE_RESTART_EXHAUSTED,
                        error=e,
                        reason=str(e),
                        restart_attempt=restart_count - 1,
                        max_restarts=max_restarts,
                        restartable=True,
                    )
                    if e.original_error:
                        raise e.original_error from e
                    raise
                logger.warning(
                    "Auto-restarting session (%d/%d): %s",
                    restart_count,
                    max_restarts,
                    e,
                )
                # Record the comprehensive session state *before* the restart
                # tears the failing CLI/provider down, so the "Connection
                # lost" failure can be debugged offline from
                # <work dir>/.kimix_cache/error_log/.
                error_snapshot = _record_restart_error(
                    self._cli,
                    phase=PHASE_SESSION_RESTART,
                    error=e,
                    reason=str(e),
                    restart_attempt=restart_count,
                    max_restarts=max_restarts,
                    restartable=True,
                )
                # Notify user via Wire
                yield TextPart(
                    text=(
                        f"\n⚠️ Connection lost ({type(e.original_error).__name__ if e.original_error else 'unknown error'}). "
                        f"Restarting session (attempt {restart_count}/{max_restarts})...\n"
                        + (
                            f"Debug snapshot: {error_snapshot}\n"
                            if error_snapshot is not None
                            else ""
                        )
                    )
                )
                # Restart while preserving the existing session context. This
                # cancels any ongoing prompt, cleans up broken tools/providers,
                # and recreates the CLI from the same session so the next turn
                # resumes the prior conversation.
                await self._restart()
                # After _restart(), self._cancel_event is None,
                # self._closed is False, and self._cli resumes the same session.
                # current_user_input is preserved from the outer scope.
            finally:
                if self._cancel_event is cancel_event:
                    self._cancel_event = None

    def cancel(self) -> None:
        """
        Cancel the current prompt operation.

        This sets the cancel event used by the underlying KimiCLI.run call and
        results in RunCancelled being raised from the active prompt coroutine.
        """
        if self._cancel_event is not None:
            self._cancel_event.set()

    async def _delete_session_dir(self) -> None:
        """Best-effort removal of this session's directory.

        ``CliSession.delete`` removes the tree with a single
        ``shutil.rmtree(..., ignore_errors=True)``, which reports nothing when a
        file inside is still held and silently leaves a half-deleted directory
behind — on Windows that is exactly what an anti-virus scan or a tool that
has not released a JSONL file does.
Verify the result and fall back to the synchronous deleter, which closes
retained JSONL handles and retries for a couple of seconds.  Never raises:
callers are teardown paths.
        """
        cli = getattr(self, "_cli", None)
        cli_session = getattr(cli, "session", None)
        if cli_session is None:
            return
        try:
            session_dir = _cli_session_dir(cli_session)
        except Exception:
            session_dir = None
        try:
            await cli_session.delete()
        except Exception:
            logger.exception("Failed to delete session directory")
        if session_dir is not None and not session_dir.exists():
            return
        try:
            await asyncio.to_thread(cli_session.delete_sync)
        except Exception:
            logger.exception("Failed to delete session directory synchronously")
        if session_dir is not None and session_dir.exists():
            logger.warning("Session directory %s could not be removed", session_dir)

    async def close(self) -> None:
        """
        Close the Session and release resources.

        This cancels any ongoing prompt and cleans up tool resources.
        For anonymous sessions (created or resumed without a session_id),
        this also deletes the session's context.jsonl file
        and state.json files.

        Teardown is ordered so that the anonymous session directory is always
        removed: a failure while releasing one resource (tool cleanup, the chat
        provider, the soul) is recorded, the remaining steps and the directory
        deletion still run, and the first error is re-raised afterwards.  Without
        that, a raising tool ``cleanup()`` aborted ``close()`` *before* the
        deletion while ``_closed`` was already set — which also blocked
        ``__del__`` and every later ``close()``, leaking the directory for the
        rest of the process.
        """
        if self._closed:
            return
        self._closed = True
        if self._cancel_event is not None:
            self._cancel_event.set()

        # Stop the nested sub-process servers first (never raises; import
        # failures are logged so they cannot mask the rest of the teardown).
        try:
            from kimi_agent_sdk._server_process import stop_server_processes

            await stop_server_processes(self._server_processes)
        except Exception:
            logger.exception("Failed to stop nested sub-process servers while closing session")

        failure: BaseException | None = None
        for step in (self._cleanup_tools, self._close_chat_provider):
            try:
                await step()
            except Exception as exc:
                logger.exception("Failed to %s while closing session", step.__name__)
                if failure is None:
                    failure = exc

            # Close the underlying KimiSoul so retained JSONL handles are
        # released before process exit.
        soul = getattr(self._cli, "soul", None)
        if soul is not None:
            await _finalize_soul_memories(soul, timeout=4.0)
            try:
                await soul.close()
            except Exception as exc:
                logger.exception("Failed to close the session soul")
                if failure is None:
                    failure = exc

        if getattr(self, "_anonymous", False):
            await self._delete_session_dir()

        if failure is not None:
            raise failure

    def _session_dir_exists(self) -> bool:
        """Whether this session's directory is still on disk (never creates it)."""
        cli = getattr(self, "_cli", None)
        try:
            session_dir = _cli_session_dir(getattr(cli, "session", None))
            return session_dir is not None and session_dir.exists()
        except Exception:
            # Used from __del__/shutdown paths: never let a probe raise.
            return False

    def __del__(self):
        # ``close_sync`` applies the anonymous/named rule (anonymous sessions
        # lose their directory, named ones only have their storage released) and
        # never raises, so the destructor is a single call.  It retries the
        # removal when a previous ``close()`` could not finish it — ``_closed``
        # alone must not disarm the last cleanup path of the process.
        try:
            self.close_sync()
        except Exception:
            # Never raise from __del__; the directory removal is best-effort.
            pass

    async def __aenter__(self) -> Session:
        """Async context manager entry."""
        return self

    async def __aexit__(self, *args: Any) -> None:
        try:
            await self.close()
        finally:
            # A context-managed session is temporary: its directory is removed
            # even when teardown reported an error (``close`` already removed it
            # for anonymous sessions; this covers named ones too).
            await self._delete_session_dir()


def _build_shutdown_cleanup(session: Session) -> Any:
    """Build the process-shutdown callback for an anonymous session.

    The closure intentionally keeps a strong reference to the session so the
soul's JSONL storage stays alive (and can be closed synchronously)
until the process-shutdown callback runs.
    once the session has been renamed to a named session, and ``delete_sync``
    tolerates a missing directory, so it is safe after a normal ``close()``.
    """

    def _cleanup() -> None:
        try:
            if not getattr(session, "_anonymous", False):
                return
            session._delete_sync_best_effort()
        except Exception:
            # Process-shutdown cleanup must never raise.
            pass

    return _cleanup
