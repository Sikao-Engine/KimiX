from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

# Heavy agent dependencies are deferred via PEP 810 module-level lazy imports
# so that ``set_arg()`` — and therefore ``kimix --help`` and ``kimix --connect``
# — can run without loading the SDK stack (kosong / kimi_agent_sdk / pydantic).
# The bindings reify on first attribute use, well after argument parsing.
#
# ``orjson`` (+13 ms), ``kimix.cli_impl.utils`` (+12 ms, dominated by ``regex``)
# and ``kimix.ui.printing`` are deferred for the same reason: ``--help`` exits
# inside ``parse_args()`` and never parses a config file, never formats a
# markdown block and never prints through the kimix printing helpers. Only
# ``constants`` stays eager — it is a handful of strings and the parsed
# ``curr_dir`` that real runs need immediately.
lazy import kimix.base as base
lazy import orjson
lazy from kimi_cli.utils import startup_profile
lazy from kimix.ui.printing import print_debug, print_warning
lazy from . import utils  # noqa: F401  (re-exported for historical import paths)

from . import constants


def _load_project_mcp_config() -> dict[str, Any]:
    """Load project-level MCP config from ``.kimix/mcp.json``."""
    mcp_json_path = constants.curr_dir / ".kimix" / "mcp.json"
    if mcp_json_path.exists():
        try:
            config = orjson.loads(mcp_json_path.read_text(encoding="utf-8"))
            if isinstance(config, dict):
                print_debug(f"Loaded MCP config from {mcp_json_path}")
                return config
            print_warning(f"MCP config file {mcp_json_path} must contain a JSON object.")
        except orjson.JSONDecodeError as e:
            print_warning(f"Failed to parse MCP config file {mcp_json_path}: {e}")
        except Exception as e:
            print_warning(f"Failed to load MCP config file {mcp_json_path}: {e}")
    return {}



# Role-specific sub-provider CLI flags (``--sub_agent=yy.json`` etc.).
# Like ``--config``, these are extracted from leftover args rather than
# registered on ``argparse``, so they work both before ``--flag=<value>`` and
# after any subcommand without altering the golden ``--help`` output.
_ROLE_CONFIG_FLAGS: dict[str, str] = {
    "--sub_agent": "sub_agent",
    "--sub-agent": "sub_agent",
    "--planner": "planner",
    "--researcher": "researcher",
}


#: Task budget CLI flags. Like ``--config`` / role flags these are extracted
#: from leftover args so ``kimix --help`` keeps its golden output while both
#: ``--token-budget=2m`` and ``--token-budget 200000`` work (before or after
#: any subcommand).
_BUDGET_FLAGS = frozenset({"--token-budget", "--token_budget"})


def _parse_budget_flag_value(raw: str) -> int | None:
    from kimi_cli.soul.budget_guard import parse_token_budget

    value = parse_token_budget(raw)
    return value if value is not None and value > 0 else None


def _extract_budget_flags_from_remaining(
    args: argparse.Namespace, remaining: list[str]
) -> None:
    """Extract ``--token-budget`` from leftover args."""
    if getattr(args, "token_budget", None) is None:
        args.token_budget = None
    for i, token in enumerate(remaining):
        flag, eq, value = token.partition("=")
        if flag not in _BUDGET_FLAGS:
            continue
        raw = value if eq else (remaining[i + 1] if i + 1 < len(remaining) else "")
        parsed = _parse_budget_flag_value(raw)
        if parsed is not None:
            args.token_budget = parsed


def _extract_role_configs_from_remaining(args: argparse.Namespace, remaining: list[str]) -> None:
    """Extract ``--sub_agent`` / ``--planner`` / ``--researcher`` from leftover args.

    Supports both ``--flag=<value>`` and ``--flag <value>`` (same forms as
    ``--config``). The last occurrence wins.
    """
    for dest in _ROLE_CONFIG_FLAGS.values():
        if getattr(args, dest, None) is None:
            setattr(args, dest, None)

    for i, token in enumerate(remaining):
        flag, eq, value = token.partition("=")
        dest = _ROLE_CONFIG_FLAGS.get(flag)
        if dest is None:
            continue
        if eq:
            setattr(args, dest, value)
        elif i + 1 < len(remaining):
            setattr(args, dest, remaining[i + 1])


def _extract_config_from_remaining(args: argparse.Namespace, remaining: list[str]) -> None:
    """Extract the config path from remaining (unparsed) args.

    Supported forms:
      - ``--config <value>`` / ``--config=<value>``  (canonical)
      - ``--<name>.json``                            (shorthand: any leftover
        ``--*.json`` token is treated as a config file path, e.g.
        ``kimix --qwen_flash.json``)
    """
    _extract_role_configs_from_remaining(args, remaining)
    _extract_budget_flags_from_remaining(args, remaining)

    for i, token in enumerate(remaining):
        if token.startswith("--config="):
            args.config = token.split("=", 1)[1]
            return
        if token == "--config" and i + 1 < len(remaining):
            args.config = remaining[i + 1]
            return
    # Shorthand: treat a leftover `--<file>.json` token as the config path.
    # Only accept it when the file actually exists, so genuinely unknown
    # options are not silently misinterpreted.
    for token in remaining:
        if token.startswith("--") and token.lower().endswith(".json"):
            if token.partition("=")[0] in _ROLE_CONFIG_FLAGS:
                continue
            candidate = Path(token[2:])
            if not candidate.is_absolute():
                candidate = Path.cwd() / candidate
            if candidate.is_file():
                args.config = str(candidate)
                return


def _maybe_run_default_config_init(args: argparse.Namespace) -> None:
    """Create ``src/kimix/default_config.json`` when no provider is configured.

    Without this guard, starting the CLI without an explicit ``--config`` and
    without the default config file leaves the global provider unset, which
    later surfaces as a cryptic ``LLM not set`` error. When stdin is a TTY we
    run the interactive ``/init`` flow; otherwise we write a minimal template
    config so non-interactive runs (tests, CI) can still boot. The API key can
    be supplied via the ``KIMI_API_KEY`` or ``KIMIX_API_KEY`` environment
    variables when running non-interactively.
    """
    from kimix.utils.config import init as kimix_init

    if getattr(args, "config", None) is not None:
        return
    if base._default_provider is not None:
        return

    default_config_path = Path(__file__).parent.parent / "default_config.json"
    if default_config_path.exists():
        return

    from .init import default_config as _default_config_template
    from .init import init as run_init

    if sys.stdin.isatty():
        try:
            run_init(initialize=False)
        except KeyboardInterrupt:
            return
    else:
        # Non-interactive environment: write a minimal template so the CLI can
        # start. The user must set KIMI_API_KEY/KIMIX_API_KEY or edit the file.
        api_key = os.environ.get("KIMI_API_KEY") or os.environ.get("KIMIX_API_KEY") or ""
        config = orjson.loads(_default_config_template)
        config["api_key"] = api_key
        with open(default_config_path, "wb") as f:
            f.write(orjson.dumps(config, option=orjson.OPT_INDENT_2))
        print_warning(
            f"Created default config at {default_config_path}. "
            "Please set KIMI_API_KEY/KIMIX_API_KEY or edit the file."
        )

    # Reload global state with the newly created config file.
    if default_config_path.exists():
        kimix_init(
            config_path=None,
            yolo=not args.no_yolo,
            think=not args.no_think,
            skill_dir=args.skill_dir,
            manually_cot=args.manually_cot,
            colorful_print=not args.no_color,
            clean=args.clean,
            sub_agent=getattr(args, "sub_agent", None),
            planner=getattr(args, "planner", None),
            researcher=getattr(args, "researcher", None),
            token_budget=getattr(args, "token_budget", None),
        )


def set_arg() -> tuple[str | None, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="Kimi Agent CLI")
    subparsers = parser.add_subparsers(dest="command", required=False)

    serve_parser = subparsers.add_parser("serve", description="Kimix HTTP server (opencode-style)")
    serve_parser.add_argument("--host", "--hostname", default="127.0.0.1", help="Host to bind to")
    serve_parser.add_argument("--port", type=int, default=4096, help="Port to bind to")

    gui_parser = subparsers.add_parser("gui", description="Run Kimix backend + TypeScript/Vite frontend")
    gui_parser.add_argument("--host", "--hostname", default="127.0.0.1", help="Host to bind to")
    gui_parser.add_argument("--port", type=int, default=4096, help="Backend port")
    gui_parser.add_argument("--fe-port", type=int, default=5173, help="Frontend dev-server port")
    gui_parser.add_argument("--build", action="store_true", help="Run npm run build before starting the dev server")
    gui_parser.add_argument("--no-fe", action="store_true", help="Skip the frontend and start only the backend (useful when Node.js/npm/Vite are unavailable)")

    sse_cli_parser = subparsers.add_parser("ssecli", description="Kimix SSE CLI for debug")
    sse_cli_parser.add_argument(
        "--host", default="127.0.0.1", help="Host to connect to (for ssecli)"
    )
    sse_cli_parser.add_argument(
        "--port", type=int, default=4096, help="Port to connect to (for ssecli)"
    )
    sse_cli_parser.add_argument(
        "--debug",
        action="store_true",
        help="Print all SSE stream details and save to sse_log_<date>.txt",
    )

    mcp_parser = subparsers.add_parser("mcp", description="MCP server management commands")
    mcp_subparsers = mcp_parser.add_subparsers(dest="mcp_command", required=True)

    mcp_serve_parser = mcp_subparsers.add_parser(
        "serve", description="Serve Kimix as an MCP server"
    )
    mcp_serve_parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="Transport for the MCP server",
    )
    mcp_serve_parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind to for HTTP transport"
    )
    mcp_serve_parser.add_argument(
        "--port", type=int, default=4097, help="Port to bind to for HTTP transport"
    )
    mcp_serve_parser.add_argument(
        "--work-dir", type=str, default=None, help="Workspace directory for resources and session"
    )
    mcp_serve_parser.add_argument(
        "--agent-file", type=str, default=None, help="Agent specification file to load"
    )
    mcp_serve_parser.add_argument(
        "--no-resource", action="store_true", help="Do not expose file resources"
    )
    mcp_serve_parser.add_argument("--no-prompt", action="store_true", help="Do not expose prompts")

    mcp_subparsers.add_parser("list", description="List configured MCP servers")

    mcp_test_parser = mcp_subparsers.add_parser(
        "test", description="Test connection to an MCP server"
    )
    mcp_test_parser.add_argument("server_name", help="Name of the MCP server to test")

    parser.add_argument(
        "--connect",
        nargs="?",
        const="",
        default=None,
        metavar="PID",
        help="Send stdin to another Kimix CLI (optionally select its process ID)",
    )
    parser.add_argument("-c", "--clean", action="store_true", help="Delete cache file after quit")
    parser.add_argument(
        "-no_color", "--no_color", action="store_true", help="Disable colorful print"
    )
    parser.add_argument(
        "-no_think", "--no_think", action="store_true", help="Disable thinking mode"
    )
    parser.add_argument("-no_yolo", "--no_yolo", action="store_true", help="Disable YOLO mode")
    parser.add_argument("--manually-cot", action="store_true", help="Enable manually CoT mode")
    parser.add_argument(
        "--profile-startup",
        action="store_true",
        help="Print a breakdown of startup timings before the first prompt",
    )
    parser.add_argument(
        "--non-interactive",
        dest="non_interactive",
        action="store_true",
        default=None,
        help="Run without a human at the terminal (suppress gate nudges / blocker reports)",
    )
    parser.add_argument(
        "--interactive",
        dest="non_interactive",
        action="store_false",
        default=None,
        help="Force interactive mode even when stdin is not a TTY",
    )
    parser.add_argument(
        "--thinking-effort",
        type=str,
        choices=("off", "low", "medium", "high", "xhigh", "max"),
        default=None,
        help="Override thinking_effort from the provider config",
    )
    parser.add_argument(
        "--adaptive-reasoning",
        action="store_true",
        default=None,
        help="Enable adaptive per-step reasoning effort",
    )
    parser.add_argument(
        "-s",
        "--skill-dir",
        type=str,
        nargs="*",
        default=None,
        help="Specify custom skill directory(s)",
    )
    parser.add_argument(
        "--middle",
        action="store_true",
        default=False,
        help="Run Kimix middle-end (multi-provider OpenAI relay)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=argparse.SUPPRESS,
        help="Middle bind host (overrides _middle.host)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=argparse.SUPPRESS,
        help="Middle bind port (overrides _middle.port)",
    )
    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Require Authorization: Bearer TOKEN on middle requests",
    )
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        default=False,
        help="Allow binding middle to a non-loopback address",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        default=False,
        help="Probe an already-running middle from the config and exit",
    )
    parser.add_argument(
        "--reset-state",
        action="store_true",
        default=False,
        help="Delete the middle state cache before starting",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        default=False,
        help="Enable middle analyze mode (agent research metrics)",
    )
    parser.add_argument(
        "--analyze-output",
        type=str,
        default=None,
        help="Write the analyze report to this file (implies --analyze)",
    )
    parser.add_argument(
        "--analyze-format",
        type=str,
        choices=("auto", "json", "markdown"),
        default=None,
        help="Analyze report format: auto (by output extension), json, or markdown",
    )
    parser.add_argument(
        "--stream-log-dir",
        type=str,
        default=None,
        help="Directory for full per-session stream .jsonl logs (default: <analyze output dir>/streams)",
    )
    parser.add_argument(
        "--no-stream-log",
        dest="stream_log",
        action="store_false",
        default=None,
        help="Disable full per-session stream .jsonl recording in analyze mode",
    )

    # Parse args using parse_known_args first so we can detect a subcommand,
    # then re-parse with the appropriate subparser so subcommand-specific
    # arguments (e.g. --fe-port, --no-fe) are recognized.
    known_args, remaining = parser.parse_known_args()

    if known_args.command is not None:
        # Subcommand detected -- re-parse with its own parser so subcommand-specific
        # arguments (e.g. --fe-port, --no-fe) are recognized.
        # The ``mcp`` command has its own nested subparsers; the top-level parse
        # already consumed ``mcp_command`` and its options, so re-parsing would
        # fail with "required: mcp_command".
        if known_args.command == "mcp":
            args = known_args
        else:
            subparser_lookup: dict[str, argparse.ArgumentParser] = {
                "serve": serve_parser,
                "gui": gui_parser,
                "ssecli": sse_cli_parser,
            }
            sub_parser = subparser_lookup.get(known_args.command)
            if sub_parser is not None:
                args, _ = sub_parser.parse_known_args(remaining, namespace=known_args)
            else:
                args = known_args
    else:
        args = known_args

    # A connected client only forwards stdin. In particular, do not load a
    # provider config or initialize any agent/session state in this process.
    if args.command is None and args.connect is not None:
        return "connect", args

    # Process-wide CLI/env overrides (consumed by kimix.utils.config._create_config).
    non_interactive = getattr(args, "non_interactive", None)
    if non_interactive is None:
        env_ni = os.environ.get("KIMIX_NON_INTERACTIVE", "").strip().lower()
        if env_ni in ("1", "true", "yes"):
            non_interactive = True
        elif env_ni in ("0", "false", "no"):
            non_interactive = False
        else:
            non_interactive = not sys.stdin.isatty()
    base.set_default_non_interactive(bool(non_interactive))
    if getattr(args, "thinking_effort", None):
        base.set_default_thinking_effort(args.thinking_effort)
    if getattr(args, "adaptive_reasoning", None):
        base.set_default_adaptive_reasoning(True)

    if getattr(args, "profile_startup", False):
        startup_profile.enable()

    # Extract --config and role sub-provider flags from remaining args if not
    # already set (handles the case where they appear after the subcommand)
    if getattr(args, "config", None) is None:
        _extract_config_from_remaining(args, remaining)
    # Budget flags are extracted independently of --config presence.
    _extract_budget_flags_from_remaining(args, remaining)

    if getattr(args, "middle", False):
        # Middle has its own alias-map config; never pass it to kimix_init/_create_config.
        return "middle", args

    with startup_profile.span("load_project_mcp_config"):
        args.mcp_config = _load_project_mcp_config()

    # Initialize global state via kimix.utils.config.init()
    with startup_profile.span("import_kimix_utils_config"):
        from kimix.utils.config import init as kimix_init

    with startup_profile.span("kimix_init"):
        kimix_init(
            config_path=getattr(args, "config", None),
            yolo=not args.no_yolo,
            think=not args.no_think,
            skill_dir=args.skill_dir,
            manually_cot=args.manually_cot,
            colorful_print=not args.no_color,
            clean=args.clean,
            sub_agent=getattr(args, "sub_agent", None),
            planner=getattr(args, "planner", None),
            researcher=getattr(args, "researcher", None),
            token_budget=getattr(args, "token_budget", None),
        )

    # If no provider config was loaded, run the interactive init flow (or fall
    # back to a non-interactive template) so the CLI has a usable LLM config.
    with startup_profile.span("maybe_run_default_config_init"):
        _maybe_run_default_config_init(args)

    if args.command == "mcp":
        print_debug(f"Starting kimix mcp {args.mcp_command}.")
        return "mcp", args

    if args.command == "serve":
        print_debug("Starting kimix serve (opencode-style HTTP server).")
        return "serve", args

    if args.command == "gui":
        print_debug("Starting kimix gui (backend + frontend).")
        return "gui", args

    if args.command == "ssecli":
        print_debug("Starting kimix SSE cli (opencode-style HTTP CLI for debugging).")
        return "ssecli", args
    return None, args
