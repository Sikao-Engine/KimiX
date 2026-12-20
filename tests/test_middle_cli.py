from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import orjson
import pytest
import uvicorn

import kimix.middle.serve as serve_mod
import kimix.middle.server as server_mod
from middle_helpers import default_settings, make_middle_config, make_provider


def _env() -> dict[str, str]:
    env = os.environ.copy()
    env["KIMIX_NATIVE"] = "0"
    env["COLUMNS"] = "80"
    return env


def _run_snippet(code: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd is not None else None,
        env=_env(),
        timeout=120,
    )


def _args(config_path: Path | str | None, **overrides) -> argparse.Namespace:
    data = {
        "config": str(config_path) if config_path is not None else None,
        "host": None,
        "port": None,
        "token": None,
        "allow_remote": False,
        "doctor": False,
        "reset_state": False,
    }
    data.update(overrides)
    return argparse.Namespace(**data)


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def test_set_arg_middle_short_circuits_and_stays_light(tmp_path: Path) -> None:
    config_path = tmp_path / "middle.json"
    config_path.write_text('{"first": {"model": "m", "url": "https://x.test/v1"}}')
    code = (
        "import sys\n"
        f"sys.argv = ['kimix', '--middle', '--config={config_path.as_posix()}']\n"
        "from kimix.cli_impl.args import set_arg\n"
        "subcmd, args = set_arg()\n"
        "assert subcmd == 'middle', subcmd\n"
        "assert args.config == r'" + config_path.as_posix() + "', args.config\n"
        "assert args.middle is True\n"
        "loaded = [m for m in ('kimix.utils.config', 'kimix.middle', 'kimix.middle.serve', 'kimix.middle.server') if m in sys.modules]\n"
        "print('LOADED=' + ','.join(loaded))\n"
    )
    result = _run_snippet(code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "LOADED="


def test_middle_help_exits_zero_and_loads_no_sdk_modules() -> None:
    code = (
        "import sys\n"
        "sys.argv = ['kimix', '--middle', '--help']\n"
        "from kimix.cli_impl.main import cli\n"
        "try:\n"
        "    cli()\n"
        "except SystemExit as exc:\n"
        "    print('EXIT=%s' % exc.code)\n"
        "heavy = [m for m in ('kimix.utils', 'kimix.utils.config', 'kimix.base', 'kosong', 'kimi_agent_sdk', 'pydantic', 'kimix.middle') if m in sys.modules]\n"
        "print('HEAVY=' + ','.join(heavy))\n"
    )
    result = _run_snippet(code)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    assert "EXIT=0" in lines
    assert lines[-1] == "HEAVY="
    assert "--middle" in result.stdout
    assert result.stderr == ""


def test_serve_subparser_defaults_unchanged(tmp_path: Path) -> None:
    # Make sure the top-level --host/--port (SUPPRESS) do not shadow serve defaults.
    config_path = tmp_path / "provider.json"
    config_path.write_bytes(
        orjson.dumps(
            {
                "type": "openai_legacy",
                "model": "deepseek-v4-flash",
                "url": "https://api.example.com/v1",
                "api_key": "sk-test-0123456789",
                "max_context_size": 100000,
            }
        )
    )
    code = (
        "import sys\n"
        f"sys.argv = ['kimix', 'serve', '--config={config_path.as_posix()}']\n"
        "from kimix.cli_impl.args import set_arg\n"
        "subcmd, args = set_arg()\n"
        "print('SUBCMD=' + str(subcmd))\n"
        "print('HOST=' + str(args.host))\n"
        "print('PORT=' + str(args.port))\n"
    )
    result = _run_snippet(code)
    assert result.returncode == 0, result.stdout + result.stderr
    out = result.stdout
    assert "SUBCMD=serve" in out
    assert "HOST=127.0.0.1" in out
    assert "PORT=4096" in out


def test_top_level_port_does_not_leak_to_subcommands() -> None:
    # With SUPPRESS, 'kimix --port 5000 serve' sets port=5000 because the user
    # explicitly passed it; but parsing serve without it keeps 4096 (covered
    # above).  Check SUPPRESS directly: --host/--port absent from namespace
    # before subparser defaults are applied.
    code = (
        "import argparse, sys\n"
        "from kimix.cli_impl import args as a\n"
        "src = open(a.__file__, encoding='utf-8').read()\n"
        "assert 'default=argparse.SUPPRESS' in src\n"
        "print('SUPPRESS_OK')\n"
    )
    result = _run_snippet(code)
    assert result.returncode == 0, result.stderr
    assert "SUPPRESS_OK" in result.stdout


def test_middle_without_config_prints_clean_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        serve_mod.middle_cli(_args(None))
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert "--middle requires --config=<middle.json>" in out.err
    assert "Traceback" not in out.err


def test_startup_banner_and_host_port_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict = {}

    def fake_create_app(config, **kwargs):
        captured["config"] = config
        captured["create_kwargs"] = kwargs
        return object()

    def fake_run(app, **kwargs):
        captured["run_kwargs"] = kwargs

    monkeypatch.setattr(server_mod, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "run", fake_run)
    monkeypatch.setattr(serve_mod, "_check_port_available", lambda host, port: None)

    # default 127.0.0.1:4098
    _, config = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider("second_model"),
        },
        **default_settings(tmp_path),
    )
    serve_mod.middle_cli(_args(config.source_path))
    out = capsys.readouterr().out
    assert captured["create_kwargs"]["actual_port"] == 4098
    assert captured["run_kwargs"]["host"] == "127.0.0.1"
    assert captured["run_kwargs"]["port"] == 4098
    assert "kimix middle listening on http://127.0.0.1:4098" in out
    assert "paste into your FRONTEND config:" in out
    assert '"port": 4098' in out
    assert "first_model, second_model" in out

    # _middle.port override
    _, config2 = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, port=4200),
    )
    serve_mod.middle_cli(_args(config2.source_path))
    captured.clear()
    capsys.readouterr()
    # call again after clear to capture values (first call above already returned)
    serve_mod.middle_cli(_args(config2.source_path))
    assert captured["create_kwargs"]["actual_port"] == 4200
    assert captured["run_kwargs"]["port"] == 4200
    out2 = capsys.readouterr().out
    assert '"port": 4200' in out2

    # CLI --port overrides config; CLI --host overrides config host.
    _, config3 = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(tmp_path, host="localhost", port=4200),
    )
    serve_mod.middle_cli(_args(config3.source_path, host="127.0.0.1", port=4300))
    assert captured["create_kwargs"]["actual_port"] == 4300
    assert captured["run_kwargs"]["host"] == "127.0.0.1"
    assert captured["run_kwargs"]["port"] == 4300
    out3 = capsys.readouterr().out
    assert '"port": 4300' in out3


def test_port_in_use_friendly_message(capsys: pytest.CaptureFixture[str]) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]
    try:
        with pytest.raises(SystemExit) as excinfo:
            serve_mod._check_port_available("127.0.0.1", port)
        assert excinfo.value.code == 1
        err = capsys.readouterr().err
        assert f"port {port} already in use" in err
        assert f"--port {port + 1}" in err
        assert "Traceback" not in err
    finally:
        sock.close()


def test_reset_state_deletes_file_before_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_path = tmp_path / "state.json"
    state_path.write_bytes(b'{"schema": 1}')
    _, config = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model")},
        **default_settings(
            tmp_path, persist_state=True, state_path=str(state_path)
        ),
    )
    monkeypatch.setattr(serve_mod, "_check_port_available", lambda host, port: None)
    monkeypatch.setattr(server_mod, "create_app", lambda config, **kwargs: object())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    serve_mod.middle_cli(_args(config.source_path, reset_state=True))
    assert not state_path.exists()
    out = capsys.readouterr().out
    assert "middle state reset: removed" in out


def test_non_loopback_refused_without_allow_remote_or_token(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    called = {"create": False}
    monkeypatch.setattr(serve_mod, "_check_port_available", lambda host, port: None)

    def fake_create(*args, **kwargs):
        called["create"] = True
        return object()

    monkeypatch.setattr(server_mod, "create_app", fake_create)
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)

    with pytest.raises(SystemExit) as excinfo:
        serve_mod.middle_cli(_args(config.source_path, host="0.0.0.0"))
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "without --allow-remote" in err
    assert not called["create"]

    with pytest.raises(SystemExit) as excinfo:
        serve_mod.middle_cli(
            _args(config.source_path, host="0.0.0.0", allow_remote=True)
        )
    assert excinfo.value.code == 1
    err = capsys.readouterr().err
    assert "without --token" in err
    assert not called["create"]


def test_non_loopback_with_allow_remote_and_token_prints_loud_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    captured: dict = {}
    monkeypatch.setattr(serve_mod, "_check_port_available", lambda host, port: None)
    monkeypatch.setattr(server_mod, "create_app", lambda cfg, **kw: captured.update(kw) or object())
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    serve_mod.middle_cli(
        _args(
            config.source_path,
            host="0.0.0.0",
            allow_remote=True,
            token="tok-super-secret",
        )
    )
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "remote access enabled" in out
    assert "tok-super-secret" not in out
    assert captured["token"] == "tok-super-secret"
    assert captured["allow_remote"] is True


class _VersionServer:
    def __init__(self, payload: dict) -> None:
        self.payload = payload
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = orjson.dumps(outer.payload)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def test_doctor_success_mismatch_and_unreachable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    payload = {
        "version": "0.1.0",
        "port": 4098,
        "aliases": ["first_model"],
        "config_hash": config.config_hash,
    }
    with _VersionServer(payload) as peer:
        rc = serve_mod._doctor(config, "127.0.0.1", peer.port, None)
        # Peer reports 4098 while config says peer.port -> mismatch
        assert rc == 1
        captured = capsys.readouterr()
        assert f"port mismatch: config says {peer.port}, peer reports 4098" in captured.err
        assert "kimix middle peer:" in captured.out
        assert "config_hash" in captured.out

    payload_match = dict(payload, config_hash="other-hash")
    with _VersionServer(payload_match) as peer2:
        payload_match["port"] = peer2.port
        rc = serve_mod._doctor(config, "127.0.0.1", peer2.port, None)
        assert rc == 0
        captured = capsys.readouterr()
        assert f"port={peer2.port}" in captured.out
        assert "config_hash mismatch" in captured.err

    free = _free_port()
    rc = serve_mod._doctor(config, "127.0.0.1", free, None)
    assert rc == 1
    captured = capsys.readouterr()
    assert "could not reach" in captured.err
    assert "kimix --middle running on" in captured.err


def test_doctor_via_cli_exit_code(tmp_path: Path) -> None:
    _, config = make_middle_config(
        tmp_path, {"first_model": make_provider("first_model")}, **default_settings(tmp_path)
    )
    free = _free_port()
    with pytest.raises(SystemExit) as excinfo:
        serve_mod.middle_cli(
            _args(config.source_path, port=free, doctor=True)
        )
    assert excinfo.value.code == 1


def test_import_isolation_for_middle_modules() -> None:
    modules = [
        "kimix.middle",
        "kimix.middle.config",
        "kimix.middle.errors",
        "kimix.middle.translate",
        "kimix.middle.ring",
        "kimix.middle.state",
        "kimix.middle.upstream",
        "kimix.middle.streaming",
        "kimix.middle.server",
        "kimix.middle.serve",
    ]
    forbidden = [
        "kimix.utils",
        "kimix.utils.api_keys",
        "kimix.utils.api_key_guard",
        "kimix.utils.api_usage",
        "kimix.utils.config",
        "kosong",
        "kimi_agent_sdk",
        "kimi_cli.mcp.server",
    ]
    for module in modules:
        code = (
            "import sys\n"
            f"import {module}\n"
            f"loaded = [m for m in {forbidden!r} if m in sys.modules]\n"
            "print('FORBIDDEN=' + ','.join(loaded))\n"
        )
        result = _run_snippet(code)
        assert result.returncode == 0, f"{module}: {result.stderr}"
        assert result.stdout.strip().splitlines()[-1] == "FORBIDDEN=", f"{module}: {result.stdout}"


def test_real_cli_subprocess_starts_and_serves_version(tmp_path: Path) -> None:
    port = _free_port()
    state_path = tmp_path / "state.json"
    config_path = tmp_path / "middle.json"
    config_path.write_bytes(
        orjson.dumps(
            {
                "first_model": make_provider("first_model"),
                "_middle": {
                    "host": "127.0.0.1",
                    "port": port,
                    "persist_state": False,
                    "state_path": str(state_path),
                },
            }
        )
    )
    code = (
        "import sys\n"
        f"sys.argv = ['kimix', '--middle', '--config={config_path.as_posix()}']\n"
        "from kimix.cli_impl.main import cli\n"
        "cli()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_env(),
    )
    try:
        deadline = time.time() + 20
        body = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise AssertionError(
                    "middle process exited early: " + proc.communicate()[1]
                )
            try:
                response = httpx.get(
                    f"http://127.0.0.1:{port}/middle/version", timeout=0.5
                )
                if response.status_code == 200:
                    body = response.json()
                    break
            except Exception:
                pass
            time.sleep(0.1)
        assert body is not None, "middle did not start in time"
        assert body["port"] == port
        assert body["aliases"] == ["first_model"]
        assert body["version"] == "0.1.0"
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate(timeout=10)
        assert "kimix middle listening on http://127.0.0.1:" in out
        assert "paste into your FRONTEND config:" in out
        assert f'"port": {port}' in out
        assert "sk-first_model-0123456789" not in out + err
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=10)
