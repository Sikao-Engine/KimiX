from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import typer

if TYPE_CHECKING:
    from kimi_cli.session import Session

from ._lazy_group import LazySubcommandGroup

cli = typer.Typer(
    cls=LazySubcommandGroup,
    epilog="""\b\
Documentation:        https://moonshotai.github.io/kimi-cli/\n
LLM friendly version: https://moonshotai.github.io/kimi-cli/llms.txt""",
    add_completion=False,
    context_settings={"help_option_names": ["-h", "--help"]},
    help="Kimi, your next CLI agent.",
)

class ExitCode:
    SUCCESS = 0
    FAILURE = 1
    RETRYABLE = 75  # EX_TEMPFAIL from sysexits.h



def _strip_session_id_suffix(title: str, session_id: str) -> str:
    """Remove the trailing `` (session_id)`` suffix from a session title, if present."""
    suffix = f" ({session_id})"
    return title.rsplit(suffix, 1)[0] if title.endswith(suffix) else title


def _version_callback(value: bool) -> None:
    if value:
        from kimi_cli.constant import get_version

        typer.echo(f"kimi, version {get_version()}")
        raise typer.Exit()


@cli.callback(invoke_without_command=True)
def kimi(
    ctx: typer.Context,
    # Meta
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            "-V",
            help="Show version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = False,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            help="Print verbose information. Default: no.",
        ),
    ] = False,
    debug: Annotated[
        bool,
        typer.Option(
            "--debug",
            help="Log debug information. Default: no.",
        ),
    ] = False,
    # Basic configuration
    local_work_dir: Annotated[
        Path | None,
        typer.Option(
            "--work-dir",
            "-w",
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            writable=True,
            help="Working directory for the agent. Default: current directory.",
        ),
    ] = None,
    local_add_dirs: Annotated[
        list[Path] | None,
        typer.Option(
            "--add-dir",
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            help=(
                "Add an additional directory to the workspace scope. "
                "Can be specified multiple times."
            ),
        ),
    ] = None,
    session_id: Annotated[
        str | None,
        typer.Option(
            "--session",
            "--resume",
            "-S",
            "-r",
            help="Resume a session. With ID: resume that session.",
        ),
    ] = None,
    continue_: Annotated[
        bool,
        typer.Option(
            "--continue",
            "-C",
            help="Continue the previous session for the working directory. Default: no.",
        ),
    ] = False,
    config_string: Annotated[
        str | None,
        typer.Option(
            "--config",
            help="Config TOML/JSON string to load. Default: none.",
        ),
    ] = None,
    config_file: Annotated[
        Path | None,
        typer.Option(
            "--config-file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Config TOML/JSON file to load. Default: ~/.kimi/config.toml.",
        ),
    ] = None,
    model_name: Annotated[
        str | None,
        typer.Option(
            "--model",
            "-m",
            help="LLM model to use. Default: default model set in config file.",
        ),
    ] = None,
    thinking: Annotated[
        bool | None,
        typer.Option(
            "--thinking/--no-thinking",
            help="Enable thinking mode. Default: default thinking mode set in config file.",
        ),
    ] = None,
    # Run mode
    yolo: Annotated[
        bool,
        typer.Option(
            "--yolo",
            "--yes",
            "-y",
            "--auto-approve",
            help="Automatically approve all actions. Default: no.",
        ),
    ] = False,
    afk: Annotated[
        bool,
        typer.Option(
            "--afk",
            help=(
                "Run in afk (away-from-keyboard) mode: no user is present, "
                "AskUserQuestion is auto-dismissed, and tool calls are auto-approved. "
                "Default: no."
            ),
        ),
    ] = False,
    # Customization
    agent: Annotated[
        Literal["default", "okabe"] | None,
        typer.Option(
            "--agent",
            help="Builtin agent specification to use. Default: builtin default agent.",
        ),
    ] = None,
    agent_file: Annotated[
        Path | None,
        typer.Option(
            "--agent-file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Custom agent specification file. Default: builtin default agent.",
        ),
    ] = None,
    mcp_config_file: Annotated[
        list[Path] | None,
        typer.Option(
            "--mcp-config-file",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help=(
                "MCP config file to load. Add this option multiple times to specify multiple MCP "
                "configs. Default: none."
            ),
        ),
    ] = None,
    mcp_config: Annotated[
        list[str] | None,
        typer.Option(
            "--mcp-config",
            help=(
                "MCP config JSON to load. Add this option multiple times to specify multiple MCP "
                "configs. Default: none."
            ),
        ),
    ] = None,
    local_skills_dir: Annotated[
        list[Path] | None,
        typer.Option(
            "--skills-dir",
            exists=True,
            file_okay=False,
            dir_okay=True,
            readable=True,
            help="Custom skills directories (repeatable). Overrides default discovery.",
        ),
    ] = None,
    # Loop control
    max_steps_per_turn: Annotated[
        int | None,
        typer.Option(
            "--max-steps-per-turn",
            min=1,
            help="Maximum number of steps in one turn. Default: from config.",
        ),
    ] = None,
    max_retries_per_step: Annotated[
        int | None,
        typer.Option(
            "--max-retries-per-step",
            min=1,
            help="Maximum number of retries in one step. Default: from config.",
        ),
    ] = None,
):
    """Kimi, your next CLI agent."""
    import asyncio
    import inspect

    import orjson

    from kimi_cli.utils.proctitle import init_process_name

    init_process_name("Kimi Code")

    # Windows-only, process-wide: CPython's proactor transport prints
    # "Exception in callback _ProactorBasePipeTransport._call_connection_lost"
    # + ConnectionResetError (WinError 10054) whenever a peer resets a socket
    # while it is being closed (killed sub-process, dropped keep-alive HTTP
    # connection, session-server bridge teardown, session teardown). Demote
    # exactly that pair to a debug log before any loop exists.
    from kimi_cli.utils.asyncio_noise import suppress_proactor_reset_noise

    suppress_proactor_reset_noise()

    if ctx.invoked_subcommand is not None:
        return  # skip rest if a subcommand is invoked

    del version  # handled in the callback

    from kaos.path import KaosPath

    from kimi_cli.agentspec import DEFAULT_AGENT_FILE, OKABE_AGENT_FILE
    from kimi_cli.app import KimiCLI, enable_logging
    from kimi_cli.config import Config, load_config_from_string
    from kimi_cli.exception import ConfigError
    from kimi_cli.hooks import events as hook_events
    from kimi_cli.metadata import load_metadata, save_metadata
    from kimi_cli.session import Session
    from kimi_cli.utils.logging import logger, open_original_stderr, redirect_stderr_to_logger

    from .mcp import get_global_mcp_config_file

    # Don't redirect stderr during argument parsing. Our stderr redirector
    # replaces fd=2 with a pipe, which would swallow Click/Typer startup errors.
    # Redirection is installed later, right before KimiCLI.create(), so that
    # MCP server stderr noise is captured into logs from the start.
    enable_logging(debug, redirect_stderr=False)

    def _emit_fatal_error(message: str) -> None:
        # Prefer writing to the original stderr fd even if we later redirect fd=2.
        # This ensures fatal errors are visible to the user.
        with open_original_stderr() as stream:
            if stream is not None:
                stream.write((message.rstrip() + "\n").encode("utf-8", errors="replace"))
                stream.flush()
                return
        typer.echo(message, err=True)

    if session_id is not None:
        session_id = session_id.strip() or None

    conflict_option_sets = [
        {
            "--agent": agent is not None,
            "--agent-file": agent_file is not None,
        },
        {
            "--continue": continue_,
            "--session": session_id is not None,
        },
        {
            "--config": config_string is not None,
            "--config-file": config_file is not None,
        },
    ]
    for option_set in conflict_option_sets:
        active_options = [flag for flag, active in option_set.items() if active]
        if len(active_options) > 1:
            raise typer.BadParameter(
                f"Cannot combine {', '.join(active_options)}.",
                param_hint=active_options[0],
            )

    if agent is not None:
        match agent:
            case "default":
                agent_file = DEFAULT_AGENT_FILE
            case "okabe":
                agent_file = OKABE_AGENT_FILE

    config: Config | Path | None = None
    if config_string is not None:
        config_string = config_string.strip()
        if not config_string:
            raise typer.BadParameter("Config cannot be empty", param_hint="--config")
        try:
            config = load_config_from_string(config_string)
        except ConfigError as e:
            raise typer.BadParameter(str(e), param_hint="--config") from e
    elif config_file is not None:
        config = config_file

    file_configs = list(mcp_config_file or [])
    raw_mcp_config = list(mcp_config or [])

    # Use default MCP config file if no MCP config is provided
    if not file_configs:
        default_mcp_file = get_global_mcp_config_file()
        if default_mcp_file.exists():
            file_configs.append(default_mcp_file)

    try:
        mcp_configs = [orjson.loads(conf.read_text(encoding="utf-8")) for conf in file_configs]
    except orjson.JSONDecodeError as e:
        raise typer.BadParameter(f"Invalid JSON: {e}", param_hint="--mcp-config-file") from e

    try:
        mcp_configs += [orjson.loads(conf) for conf in raw_mcp_config]
    except orjson.JSONDecodeError as e:
        raise typer.BadParameter(f"Invalid JSON: {e}", param_hint="--mcp-config") from e

    skills_dirs: list[KaosPath] | None = None
    if local_skills_dir:
        skills_dirs = [KaosPath.unsafe_from_local_path(p) for p in local_skills_dir]

    work_dir = KaosPath.unsafe_from_local_path(local_work_dir) if local_work_dir else KaosPath.cwd()

    # Tracks the most recently created/loaded session so that _reload_loop's
    # exception handler can clean it up even when _run() fails before returning.
    _latest_created_session: Session | None = None

    async def _run(session_id: str | None, prefill_text: str | None = None) -> tuple[Session, int]:
        """
        Create/load session and run the CLI instance.

        Returns:
            The session and the exit code (0 = success, 1 = failure, 75 = retryable).
        """
        # Use daemon threads for asyncio.to_thread() so Ctrl+C does not
        # block interpreter shutdown with "Exception ignored while joining a
        # thread in _thread._shutdown()".
        from kimi_cli.utils.executor import install_daemon_thread_pool_executor

        install_daemon_thread_pool_executor()
        # Track if we're resuming an existing session (vs creating new)
        resumed = False
        anonymous = False

        if session_id is not None:
            session = await Session.find(work_dir, session_id)
            if session is None:
                logger.info(
                    "Session {session_id} not found, creating new session",
                    session_id=session_id,
                )
                session = await Session.create(work_dir, session_id)
            else:
                # Only count as "resumed" if the session has actual turns.
                # Sessions created by /new, /undo (turn 0), /fork
                # may have a custom_title but no wire content — treat as startup.
                resumed = not session.wire_file.is_empty()
            logger.info("Resuming session: {session_id}", session_id=session.id)
        elif continue_:
            session = await Session.continue_(work_dir)
            if session is None:
                raise typer.BadParameter(
                    "No previous session found for the working directory",
                    param_hint="--continue",
                )
            resumed = True  # Continuing previous session
            logger.info("Continuing previous session: {session_id}", session_id=session.id)
        else:
            session = await Session.create(work_dir)
            anonymous = True
            logger.info("Created new session: {session_id}", session_id=session.id)

        nonlocal _latest_created_session
        _latest_created_session = session

        # Add CLI-provided additional directories to session state
        if local_add_dirs:
            from kimi_cli.utils.path import is_within_directory

            canonical_work_dir = work_dir.canonical()
            changed = False
            for d in local_add_dirs:
                dir_path = KaosPath.unsafe_from_local_path(d).canonical()
                dir_str = str(dir_path)
                # Skip dirs within work_dir (already accessible)
                if is_within_directory(dir_path, canonical_work_dir):
                    logger.info(
                        "Skipping --add-dir {dir}: already within working directory",
                        dir=dir_str,
                    )
                    continue
                if dir_str not in session.state.additional_dirs:
                    session.state.additional_dirs.append(dir_str)
                    changed = True
            if changed:
                session.save_state()

        # Redirect stderr *before* KimiCLI.create() so that MCP server
        # subprocesses (e.g. mcp-remote OAuth debug logs) write to the log
        # file instead of polluting the user's terminal.  CLI argument
        # parsing has already succeeded at this point, so Typer/Click
        # startup errors are no longer a concern.  Fatal errors from
        # create() are still visible because _emit_fatal_error() writes to
        # the saved original stderr fd.
        redirect_stderr_to_logger()

        instance = await KimiCLI.create(
            session,
            config=config,
            model_name=model_name,
            thinking=thinking,
            yolo=yolo,
            afk=afk,
            runtime_afk=False,
            resumed=resumed,
            anonymous=anonymous,
            agent_file=agent_file,
            mcp_configs=mcp_configs,
            skills_dirs=skills_dirs,
            max_steps_per_turn=max_steps_per_turn,
            max_retries_per_step=max_retries_per_step,
        )

        # --- SessionStart hook ---
        _session_source = "resume" if resumed else "startup"
        await instance.soul.hook_engine.trigger(
            "SessionStart",
            matcher_value=_session_source,
            input_data=hook_events.session_start(
                session_id=session.id,
                cwd=str(work_dir),
                source=_session_source,
            ),
        )

        # Install stderr redirection only after initialization succeeded, so runtime
        # stderr noise is captured into logs without hiding startup failures.
        redirect_stderr_to_logger()
        preserve_background_tasks = False
        try:
            await instance.run_wire_stdio()
            exit_code = ExitCode.SUCCESS
        finally:
            # --- SessionEnd cross-session memory extraction (Phase 5 D9) ---
            with contextlib.suppress(Exception):
                from kimi_cli.memory.lifecycle import finalize_session_memories

                await finalize_session_memories(instance.soul, timeout=4.0)

            # --- SessionEnd hook ---
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    instance.soul.hook_engine.trigger(
                        "SessionEnd",
                        matcher_value="exit",
                        input_data=hook_events.session_end(
                            session_id=session.id,
                            cwd=str(work_dir),
                            reason="exit",
                        ),
                    ),
                    timeout=5,
                )

            if not preserve_background_tasks:
                await instance.shutdown_background_tasks()
                await instance.await_bg_tasks_shutdown()
                await _close_llm_client(instance)

        return session, exit_code

    async def _close_llm_client(instance: KimiCLI) -> None:
        """Best-effort close of the LLM's underlying HTTP client."""
        llm = getattr(instance._runtime, "llm", None)
        if llm is None:
            return
        chat_provider = getattr(llm, "chat_provider", None)
        if chat_provider is None:
            return
        for attr_name in ("client", "_client"):
            client = getattr(chat_provider, attr_name, None)
            if client is None:
                continue
            close = getattr(client, "close", None)
            if not callable(close):
                continue
            try:
                result = close()
            except Exception:
                return
            if inspect.isawaitable(result):
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(result, timeout=5.0)
            return

    async def _delete_empty_session(session: Session) -> None:
        """Delete an empty session directory and clear last_session_id if it pointed to it."""
        logger.info(
            "Session {session_id} has empty context, removing it",
            session_id=session.id,
        )
        await session.delete()
        meta = load_metadata()
        wdm = meta.get_work_dir_meta(session.work_dir)
        if wdm is not None and wdm.last_session_id == session.id:
            wdm.last_session_id = None
            save_metadata(meta)

    def _print_resume_hint(session: Session) -> None:
        """Print a hint for resuming the session after exit."""
        if not session.is_empty():
            _emit_fatal_error(f"\nTo resume this session: kimi -r {session.id}")

    async def _post_run(last_session: Session, exit_code: int) -> None:
        _print_resume_hint(last_session)
        if last_session.is_empty():
            # Always clean up empty sessions regardless of exit code
            await _delete_empty_session(last_session)
        elif exit_code == ExitCode.SUCCESS:
            metadata = load_metadata()
            work_dir_meta = metadata.get_work_dir_meta(last_session.work_dir)
            if work_dir_meta is None:
                logger.warning(
                    "Work dir metadata missing when marking last session, recreating: {work_dir}",
                    work_dir=last_session.work_dir,
                )
                work_dir_meta = metadata.new_work_dir_meta(last_session.work_dir)
            work_dir_meta.last_session_id = last_session.id
            save_metadata(metadata)

    async def _reload_loop(session_id: str | None) -> tuple[str | None, int]:
        """Run the main loop."""
        last_session, exit_code = await _run(session_id)
        await _post_run(last_session, exit_code)
        return None, exit_code

    # Warm the optional ``kimix.retrieval`` stack (numpy/OpenBLAS) on the main
    # thread *before* the event loop starts. Its first import is slow (tens of
    # ms of DLL mapping) and, when it happens later from inside ``tool_search``,
    # it stalls the loop — the LLM stream stops being drained and the session
    # appears to freeze right after a tool call. Doing it here is free (it
    # overlaps interpreter startup) and makes every later import a cache hit.
    _warm_retrieval_stack()

    try:
        _, exit_code = asyncio.run(_reload_loop(session_id))
    except (typer.BadParameter, typer.Exit):
        # Let Typer/Click format these errors (rich panel + correct exit code).
        raise
    except Exception as exc:
        import click

        if isinstance(exc, click.ClickException):
            # ClickException includes the errors Typer knows how to render; don't
            # wrap them, or we'd lose the standard error UI and exit codes.
            raise
        logger.exception("Fatal error when running CLI")
        if debug:
            import traceback

            # In debug mode, show full traceback for quick diagnosis.
            _emit_fatal_error(traceback.format_exc())
        else:
            from kimi_cli.share import get_share_dir

            log_path = get_share_dir() / "logs" / "kimi.log"
            # In non-debug mode, print a concise error and point users to logs.
            _emit_fatal_error(
                f"{exc}\n"
                f"See logs: {log_path}\n"
                "Run with --debug for full traceback, or run kimi export to share diagnostics."
            )
        raise typer.Exit(code=1) from exc
    if exit_code != ExitCode.SUCCESS:
        raise typer.Exit(code=exit_code)


def _warm_retrieval_stack() -> None:
    """Pre-import the optional BM25/numpy stack behind ``tool_search``.

    ``tool_search`` builds a BM25 index over the extension tool table. The
    accelerated path imports ``kimix.retrieval`` (numpy + OpenBLAS). If that
    import is deferred until the first ``tool_search`` call it runs *inside the
    event loop*: the mapping work blocks the loop, the already-arriving LLM
    stream is not drained, and the session looks frozen right after a tool
    call (observed: tens of seconds of dead air, then the stream resumes).

    Importing it here — on the main thread, before ``asyncio.run`` — turns the
    later import inside ``tool_search`` into a ``sys.modules`` cache hit.
    Failures are non-fatal: ``ToolSearchIndex`` falls back to pure-Python BM25.
    """
    try:
        from kimi_cli.tools.tool_search.index import warm_retrieval_import

        warm_retrieval_import()
        # Phase 3: bind the repo hybrid-retrieval backend classes on the main
        # thread too, so worker-thread searches never trigger a lazy import.
        from kimi_cli.repo.hybrid_search import warm_hybrid_search_import

        warm_hybrid_search_import()
    except Exception:  # pragma: no cover - warmup must never break startup
        logger.debug("kimix.retrieval warmup unavailable; using pure-Python BM25")


@cli.command()
def login(
    provider: Annotated[
        str,
        typer.Argument(
            help="OAuth provider to log into (kimi or xai).",
            case_sensitive=False,
        ),
    ] = "kimi",
    json: bool = typer.Option(
        False,
        "--json",
        help="Emit OAuth events as JSON lines.",
    ),
    api_key: Annotated[
        str | None,
        typer.Option(
            "--api-key",
            help="Register a plain API key for xai instead of using OAuth.",
        ),
    ] = None,
) -> None:
    """Login to an OAuth provider account (kimi or xai)."""
    import asyncio
    from collections.abc import AsyncIterator, Callable

    from rich.console import Console
    from rich.status import Status

    from kimi_cli.auth.oauth import OAuthEvent, login_kimi_code, login_xai, register_xai_api_key
    from kimi_cli.config import Config, load_config

    provider = provider.lower()
    if provider != "xai" and api_key is not None:
        typer.echo("--api-key is only supported for xai.", err=True)
        raise typer.Exit(code=1)

    login_fn: Callable[[Config], AsyncIterator[OAuthEvent]]
    if provider == "xai" and api_key is not None:
        async def _xai_api_key_login(config: Config) -> AsyncIterator[OAuthEvent]:
            async for event in register_xai_api_key(config, api_key):
                yield event
        login_fn = _xai_api_key_login
    elif provider == "kimi":
        async def _kimi_login(config: Config) -> AsyncIterator[OAuthEvent]:
            async for event in login_kimi_code(config):
                yield event
        login_fn = _kimi_login
    elif provider == "xai":
        async def _xai_oauth_login(config: Config) -> AsyncIterator[OAuthEvent]:
            async for event in login_xai(config):
                yield event
        login_fn = _xai_oauth_login
    else:
        typer.echo(f"Unknown provider: {provider}. Supported: kimi, xai.", err=True)
        raise typer.Exit(code=1)

    async def _run() -> bool:
        if json:
            ok = True
            async for event in login_fn(load_config()):
                typer.echo(event.json)
                if event.type == "error":
                    ok = False
            return ok

        console = Console()
        ok = True
        status: Status | None = None
        try:
            async for event in login_fn(load_config()):
                if event.type == "waiting":
                    if status is None:
                        status = console.status("Waiting for user authorization...")
                        status.start()
                    continue
                if status is not None:
                    status.stop()
                    status = None
                match event.type:
                    case "error":
                        style = "red"
                    case "success":
                        style = "green"
                    case _:
                        style = None
                console.print(event.message, markup=False, style=style)
                if event.type == "error":
                    ok = False
        finally:
            if status is not None:
                status.stop()
        return ok

    ok = asyncio.run(_run())
    if not ok:
        raise typer.Exit(code=1)


@cli.command()
def logout(
    provider: Annotated[
        str,
        typer.Argument(
            help="OAuth provider to log out from (kimi or xai).",
            case_sensitive=False,
        ),
    ] = "kimi",
    json: bool = typer.Option(
        False,
        "--json",
        help="Emit OAuth events as JSON lines.",
    ),
) -> None:
    """Logout from an OAuth provider account (kimi or xai)."""
    import asyncio

    from rich.console import Console

    from kimi_cli.auth.oauth import logout_kimi_code, logout_xai
    from kimi_cli.config import load_config

    provider = provider.lower()
    logout_fn = {"kimi": logout_kimi_code, "xai": logout_xai}.get(provider)
    if logout_fn is None:
        typer.echo(f"Unknown provider: {provider}. Supported: kimi, xai.", err=True)
        raise typer.Exit(code=1)

    async def _run() -> bool:
        ok = True
        if json:
            async for event in logout_fn(load_config()):
                typer.echo(event.json)
                if event.type == "error":
                    ok = False
            return ok

        console = Console()
        async for event in logout_fn(load_config()):
            match event.type:
                case "error":
                    style = "red"
                case "success":
                    style = "green"
                case _:
                    style = None
            console.print(event.message, markup=False, style=style)
            if event.type == "error":
                ok = False
        return ok

    ok = asyncio.run(_run())
    if not ok:
        raise typer.Exit(code=1)


@cli.command()
def acp():
    """Run Kimi Code CLI ACP server."""
    from kimi_cli.acp import acp_main

    acp_main()


@cli.command(name="__background-task-worker", hidden=True)
def background_task_worker(
    task_dir: Annotated[Path, typer.Option("--task-dir")],
    heartbeat_interval_ms: Annotated[int, typer.Option("--heartbeat-interval-ms")] = 5000,
    control_poll_interval_ms: Annotated[int, typer.Option("--control-poll-interval-ms")] = 500,
    kill_grace_period_ms: Annotated[int, typer.Option("--kill-grace-period-ms")] = 2000,
) -> None:
    """Run background task worker subprocess (internal)."""
    import asyncio

    from kimi_cli.background import run_background_task_worker
    from kimi_cli.utils.proctitle import set_process_title

    set_process_title("kimi-code-bg-worker")

    from kimi_cli.app import enable_logging

    enable_logging(debug=False)
    asyncio.run(
        run_background_task_worker(
            task_dir,
            heartbeat_interval_ms=heartbeat_interval_ms,
            control_poll_interval_ms=control_poll_interval_ms,
            kill_grace_period_ms=kill_grace_period_ms,
        )
    )


if __name__ == "__main__":
    import sys

    if "kimi_cli.cli" not in sys.modules:
        sys.modules["kimi_cli.cli"] = sys.modules[__name__]

    sys.exit(cli())
