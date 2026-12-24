"""CLI entrypoint for ``kimix --middle`` (config load, security, doctor, uvicorn)."""

from __future__ import annotations

import socket
import sys
from pathlib import Path
from typing import Any

from .config import MiddleConfig, MiddleConfigError, load_middle_config

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _is_loopback_host(host: str) -> bool:
    return host.strip().lower().strip("[]") in _LOOPBACK_HOSTS


def _resolve_state_path(config: MiddleConfig) -> Path:
    candidate = Path(config.settings.state_path)
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    return candidate


def _resolve_analyze(args: Any, config: MiddleConfig) -> tuple[bool, Path | None, str]:
    from .analyze import resolve_analyze_options

    cli_analyze = getattr(args, "analyze", None)
    if cli_analyze is False:
        cli_analyze = None
    return resolve_analyze_options(
        config.settings,
        cli_analyze,
        getattr(args, "analyze_output", None),
        getattr(args, "analyze_format", None),
    )


def _reset_state(config: MiddleConfig) -> None:
    path = _resolve_state_path(config)
    try:
        if path.exists():
            path.unlink()
            print(f"middle state reset: removed {path}", flush=True)
        else:
            print(f"middle state reset: no state file at {path}", flush=True)
    except OSError as exc:
        print(f"warning: could not remove middle state file {path}: {exc}", file=sys.stderr)


def _check_port_available(host: str, port: int) -> None:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        sock = socket.socket(family, socket.SOCK_STREAM)
    except OSError:
        return
    try:
        sock.bind((host, port))
    except OSError as exc:
        err = getattr(exc, "errno", None)
        winerror = getattr(exc, "winerror", None)
        if err in (48, 98, 10048) or winerror == 10048:
            message = f"port {port} already in use"
            if port < 65535:
                message += f" (try --port {port + 1})"
            print(message, file=sys.stderr)
            sys.exit(1)
        # Ignore other errors; uvicorn will report them.
    finally:
        sock.close()


def _doctor(config: MiddleConfig, host: str, port: int, token: str | None) -> int:
    import httpx

    probe_host = host if host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    if ":" in probe_host and not probe_host.startswith("["):
        host_for_url = f"[{probe_host}]"
    else:
        host_for_url = probe_host
    url = f"http://{host_for_url}:{port}/middle/version"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with httpx.Client(timeout=2.0, follow_redirects=False) as client:
            response = client.get(url, headers=headers)
    except Exception as exc:
        print(
            f"could not reach {url} — is kimix --middle running on {host}:{port}? ({exc})",
            file=sys.stderr,
        )
        return 1
    if response.status_code != 200:
        print(
            f"middle at {url} returned HTTP {response.status_code}",
            file=sys.stderr,
        )
        return 1
    try:
        data = response.json()
    except Exception as exc:
        print(f"middle at {url} returned invalid JSON: {exc}", file=sys.stderr)
        return 1
    if not isinstance(data, dict):
        print(f"middle at {url} returned an unexpected payload", file=sys.stderr)
        return 1

    peer_port = data.get("port")
    print(
        f"kimix middle peer: version={data.get('version')} port={peer_port} "
        f"aliases={data.get('aliases')} config_hash={data.get('config_hash')}",
        flush=True,
    )
    if peer_port != port:
        print(
            f"port mismatch: config says {port}, peer reports {peer_port}",
            file=sys.stderr,
        )
        return 1
    if data.get("config_hash") != config.config_hash:
        print(
            "warning: config_hash mismatch: local config differs from the running middle",
            file=sys.stderr,
        )
    return 0


def middle_cli(args: Any) -> None:
    config_path = getattr(args, "config", None)
    if not config_path:
        print("--middle requires --config=<middle.json>", file=sys.stderr)
        sys.exit(1)

    try:
        config = load_middle_config(config_path)
    except MiddleConfigError as exc:
        for message in exc.messages:
            print(message, file=sys.stderr)
        sys.exit(1)

    for warning in config.warnings:
        print(f"warning: {warning}", file=sys.stderr)

    cli_host = getattr(args, "host", None)
    cli_port = getattr(args, "port", None)
    try:
        host, port = config.resolve_listen(cli_host, cli_port)
    except MiddleConfigError as exc:
        for message in exc.messages:
            print(message, file=sys.stderr)
        sys.exit(1)

    token = getattr(args, "token", None) or None
    allow_remote = bool(getattr(args, "allow_remote", False))

    if not _is_loopback_host(host):
        if not allow_remote:
            print(
                f"refusing to bind non-loopback address {host} without --allow-remote",
                file=sys.stderr,
            )
            sys.exit(1)
        if not token:
            print(
                f"refusing to bind non-loopback address {host} without --token",
                file=sys.stderr,
            )
            sys.exit(1)
        print("!!! " * 12, flush=True)
        print(
            f"!!! WARNING: kimix middle remote access enabled on {host}:{port} — "
            "non-loopback binding requires Authorization: Bearer <token> on every request",
            flush=True,
        )
        print("!!! " * 12, flush=True)

    if getattr(args, "reset_state", False):
        _reset_state(config)

    if getattr(args, "doctor", False):
        sys.exit(_doctor(config, host, port, token))

    _check_port_available(host, port)

    analyze_enabled, analyze_path, analyze_format = _resolve_analyze(args, config)

    from .server import create_app

    app = create_app(
        config,
        actual_port=port,
        token=token,
        allow_remote=allow_remote,
        host=host,
        analyze=analyze_enabled,
        analyze_output=str(analyze_path) if analyze_path is not None else None,
        analyze_format=analyze_format,
        stream_log_dir=getattr(args, "stream_log_dir", None),
        stream_log=getattr(args, "stream_log", None),
    )

    display_host = host if host not in ("0.0.0.0", "::", "") else "127.0.0.1"
    if display_host == "localhost":
        display_host = "127.0.0.1"
    url_host = (
        f"[{display_host}]"
        if ":" in display_host and not display_host.startswith("[")
        else display_host
    )
    print(f"kimix middle listening on http://{url_host}:{port}", flush=True)
    print(
        f"  ring: {', '.join(config.ring_order)} (auto -> {config.settings.ring})",
        flush=True,
    )
    if analyze_enabled and analyze_path is not None:
        print(
            f"  analyze: enabled -> {analyze_path} ({analyze_format})",
            flush=True,
        )
        if getattr(args, "stream_log", None) is not False:
            sl_dir = getattr(args, "stream_log_dir", None) or (str(analyze_path.parent / "streams"))
            print(f"  stream log: enabled -> {sl_dir} (*.jsonl per session)", flush=True)
    print("  paste into your FRONTEND config:", flush=True)
    print('    { "model": "auto", "type": "openai_legacy",', flush=True)
    print(f'      "url": "http://{url_host}/v1", "port": {port} }}', flush=True)

    import uvicorn

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        timeout_graceful_shutdown=5,
    )
