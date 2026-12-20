from __future__ import annotations

import asyncio
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import orjson
import pytest
import uvicorn

import kimix.utils.config as config_mod
from kimix.middle.server import create_app
from middle_helpers import (
    FakeUpstream,
    StreamingASGITransport,
    build_app,
    default_settings,
    make_middle_config,
    make_provider,
    single_response,
)


@pytest.fixture(autouse=True)
def _clean_probe_state(monkeypatch: pytest.MonkeyPatch):
    config_mod.clear_middle_model_probe_cache()
    monkeypatch.delenv("KIMI_API_KEY", raising=False)
    monkeypatch.delenv("KIMIX_API_KEY", raising=False)
    yield
    config_mod.clear_middle_model_probe_cache()


def test_loopback_helpers() -> None:
    assert config_mod._is_loopback_hostname("127.0.0.1")
    assert config_mod._is_loopback_hostname("localhost")
    assert config_mod._is_loopback_hostname("::1")
    assert config_mod._is_loopback_hostname("[::1]")
    assert config_mod._is_loopback_hostname("LOCALHOST")
    assert not config_mod._is_loopback_hostname("127.0.0.2")
    assert not config_mod._is_loopback_hostname(None)
    assert config_mod._is_loopback_url("http://127.0.0.1:4098/v1")
    assert config_mod._is_loopback_url("http://localhost")
    assert config_mod._is_loopback_url("http://[::1]/v1")
    assert not config_mod._is_loopback_url("https://api.example.com/v1")
    assert not config_mod._is_loopback_url(None)


@pytest.mark.parametrize(
    "provider_dict,expected",
    [
        ({"url": "http://127.0.0.1", "port": 4098}, "http://127.0.0.1:4098"),
        ({"url": "http://127.0.0.1:4098"}, "http://127.0.0.1:4098"),
        ({"url": "http://127.0.0.1:4098", "port": 4098}, "http://127.0.0.1:4098"),
        ({"url": "https://host"}, "https://host"),
        ({"url": "http://127.0.0.1/v1", "port": 4098}, "http://127.0.0.1:4098/v1"),
        ({"url": "http://127.0.0.1/v1/", "port": 4098}, "http://127.0.0.1:4098/v1/"),
        ({"url": "http://[::1]", "port": 4098}, "http://[::1]:4098"),
        ({"url": "http://127.0.0.1/v1", "port": "4098"}, "http://127.0.0.1:4098/v1"),
        (
            {"url": "http://user:pass@127.0.0.1/v1", "port": 4098},
            "http://user:pass@127.0.0.1:4098/v1",
        ),
        (
            {"url": "https://ignored.host/v1", "base_url": "http://127.0.0.1/v1", "port": 4098},
            "http://127.0.0.1:4098/v1",
        ),
        ({"url": "https://api.example.com/v1"}, "https://api.example.com/v1"),
        ({"url": "https://api.example.com/v1", "port": 443}, "https://api.example.com:443/v1"),
    ],
)
def test_compose_base_url_table(provider_dict: dict, expected: str) -> None:
    assert config_mod._compose_base_url(provider_dict) == expected


def test_compose_base_url_conflict_and_invalid_ports(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="port mismatch"):
        config_mod._compose_base_url({"url": "http://127.0.0.1:4098", "port": 5000})

    for bad in (0, 65536, "abc", True, 4098.5, []):
        with pytest.raises(ValueError):
            config_mod._compose_base_url({"url": "http://127.0.0.1", "port": bad})

    # _build_llm_provider converts ValueError into a clean exit(1).
    provider = {
        "type": "openai_legacy",
        "model": "deepseek-v4-flash",
        "url": "http://127.0.0.1:4098",
        "port": 5000,
        "api_key": "sk-x",
        "max_context_size": 100000,
    }
    with pytest.raises(SystemExit) as excinfo:
        config_mod._build_llm_provider(provider)
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert "port mismatch" in out.out + out.err


def test_compose_base_url_warns_once_for_loopback_without_port(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert config_mod._compose_base_url({"url": "http://127.0.0.1"}) == "http://127.0.0.1"
    first = capsys.readouterr()
    combined = first.out + first.err
    assert "80" in combined and "4098" in combined
    assert config_mod._compose_base_url({"url": "http://127.0.0.1"}) == "http://127.0.0.1"
    second = capsys.readouterr()
    assert "4098" not in (second.out + second.err)

    assert config_mod._compose_base_url({"url": "https://host"}) == "https://host"
    third = capsys.readouterr()
    assert "4098" not in (third.out + third.err)


def test_resolve_api_key_loopback_placeholder_and_non_loopback_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    loopback = {"type": "openai_legacy", "model": "auto", "url": "http://127.0.0.1"}
    assert config_mod._resolve_api_key(loopback) == "local"
    out = capsys.readouterr()
    combined = out.out + out.err
    assert "local" in combined
    assert "api_key not found" not in combined

    remote = {"type": "openai_legacy", "model": "x", "url": "https://api.example.com/v1"}
    assert config_mod._resolve_api_key(remote) == ""
    out = capsys.readouterr()
    combined = out.out + out.err
    assert "api_key not found" in combined


def test_resolve_api_key_env_wins_before_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("KIMI_API_KEY", "env-key")
    loopback = {"url": "http://127.0.0.1"}
    assert config_mod._resolve_api_key(loopback) == "env-key"


def test_recognized_keys_include_port_and_legacy_keys() -> None:
    keys = config_mod._get_config_recognized_keys()
    assert "port" in keys
    assert {"_cached_index", "_source_path", "_source_root"} <= keys


def test_create_config_accepts_port_without_unrecognized_warning(
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = {
        "type": "openai_legacy",
        "model": "deepseek-v4-flash",
        "url": "http://127.0.0.1",
        "port": 4098,
        "api_key": "sk-local-key",
        "max_context_size": 100000,
        "capabilities": ["thinking"],
    }
    cfg, _ = config_mod._create_config(provider)
    assert cfg.provider is not None
    assert cfg.provider.base_url == "http://127.0.0.1:4098"
    out = capsys.readouterr()
    assert "Unrecognized keys" not in (out.out + out.err)


def test_known_model_derives_without_max_context_size() -> None:
    provider = {
        "type": "openai_legacy",
        "model": "deepseek-v4-flash",
        "url": "https://api.example.com/v1",
        "api_key": "sk-x",
    }
    cfg, _ = config_mod._create_config(provider)
    assert cfg.model.max_context_size == 1_000_000
    assert cfg.model.max_tokens == 384_000


def test_non_loopback_unknown_model_without_context_still_exits(
    capsys: pytest.CaptureFixture[str],
) -> None:
    provider = {
        "type": "openai_legacy",
        "model": "totally-unknown-model-xyz",
        "url": "https://api.example.com/v1",
        "api_key": "sk-x",
    }
    with pytest.raises(SystemExit) as excinfo:
        config_mod._create_config(provider)
    assert excinfo.value.code == 1
    out = capsys.readouterr()
    assert "Unknown model 'totally-unknown-model-xyz'" in out.out + out.err


class _ModelHTTPServer:
    def __init__(
        self,
        *,
        models: dict | None = None,
        status: int = 200,
        include_middle_header: bool = True,
        version_port: int | None = None,
    ) -> None:
        self.requests: list[str] = []
        self.models = models
        self.status = status
        self.include_middle_header = include_middle_header
        self.version_port = version_port
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append(self.path)
                if self.path.endswith("/models"):
                    body = (
                        orjson.dumps(outer.models)
                        if outer.models is not None
                        else b"{}"
                    )
                    self.send_response(outer.status)
                    self.send_header("Content-Type", "application/json")
                    if outer.include_middle_header:
                        self.send_header("X-Kimix-Middle", "abc12345")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/middle/version":
                    body = orjson.dumps(
                        {"version": "0.1.0", "port": outer.version_port, "aliases": []}
                    )
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = b"{}"
                self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "_ModelHTTPServer":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def test_loopback_unknown_model_probe_hit_and_cache(
    capsys: pytest.CaptureFixture[str],
) -> None:
    models = {
        "object": "list",
        "data": [
            {
                "id": "my-model",
                "context_length": 64000,
                "max_output_tokens": 8000,
            }
        ],
    }
    with _ModelHTTPServer(models=models) as srv:
        provider = {
            "type": "openai_legacy",
            "model": "my-model",
            "url": f"http://127.0.0.1:{srv.port}",
            "api_key": "sk-local-key",
            "capabilities": ["thinking"],
        }
        cfg, _ = config_mod._create_config(provider)
        assert cfg.model.max_context_size == 64000
        assert cfg.model.max_tokens == 8000
        assert cfg.provider.base_url == f"http://127.0.0.1:{srv.port}"

        # Second build is served from the in-process cache (no second /models hit).
        cfg2, _ = config_mod._create_config(provider)
        assert cfg2.model.max_context_size == 64000
        models_hits = [p for p in srv.requests if p.endswith("/models")]
        assert len(models_hits) == 1
        # The X-Kimix-Middle header is present -> /middle/version was probed.
        assert "/middle/version" in srv.requests
    out = capsys.readouterr()
    assert "did not identify as kimix middle" not in (out.out + out.err)


def test_loopback_probe_failure_falls_back_with_warning_once(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _ModelHTTPServer(models={"data": []}) as srv:
        provider = {
            "type": "openai_legacy",
            "model": "my-missing-model",
            "url": f"http://127.0.0.1:{srv.port}/v1",
            "api_key": "sk-local-key",
            "capabilities": ["thinking"],
        }
        cfg, _ = config_mod._create_config(provider)
        assert cfg.model.max_context_size == 128000
        assert cfg.model.max_tokens == 32000
        cfg2, _ = config_mod._create_config(provider)
        assert cfg2.model.max_context_size == 128000
        models_hits = [p for p in srv.requests if p.endswith("/models")]
        assert len(models_hits) == 1
    out = capsys.readouterr()
    combined = out.out + out.err
    assert combined.count("Could not determine max_context_size") == 1
    assert f"127.0.0.1:{srv.port}" in combined
    assert "kimix --middle" in combined


def test_loopback_probe_missing_header_warns(
    capsys: pytest.CaptureFixture[str],
) -> None:
    models = {
        "data": [
            {"id": "my-model", "context_length": 64000, "max_output_tokens": 8000}
        ]
    }
    with _ModelHTTPServer(models=models, include_middle_header=False) as srv:
        provider = {
            "type": "openai_legacy",
            "model": "my-model",
            "url": f"http://127.0.0.1:{srv.port}",
            "api_key": "sk-local-key",
        }
        cfg, _ = config_mod._create_config(provider)
        assert cfg.model.max_context_size == 64000
    out = capsys.readouterr()
    assert "did not identify as kimix middle" in out.out + out.err


def test_loopback_probe_http_error_falls_back(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with _ModelHTTPServer(status=500, models={"data": []}, include_middle_header=False) as srv:
        provider = {
            "type": "openai_legacy",
            "model": "my-model",
            "url": f"http://127.0.0.1:{srv.port}",
            "api_key": "sk-local-key",
        }
        cfg, _ = config_mod._create_config(provider)
        assert cfg.model.max_context_size == 128000
        assert cfg.model.max_tokens == 32000
    out = capsys.readouterr()
    assert "Could not determine max_context_size" in out.out + out.err


def test_user_frontend_json_with_port_uses_local_key_and_synthesized_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Avoid depending on a real middle at port 4098 for this unit check.
    monkeypatch.setattr(
        config_mod, "_probe_middle_models", lambda *args, **kwargs: (128000, 32000)
    )
    user_json = {
        "model": "auto",
        "capabilities": ["thinking"],
        "url": "http://127.0.0.1",
        "port": 4098,
        "type": "openai_legacy",
    }
    cfg, _ = config_mod._create_config(user_json)
    assert cfg.provider is not None
    assert cfg.provider.base_url == "http://127.0.0.1:4098"
    assert cfg.provider.api_key.get_secret_value() == "local"
    assert cfg.model.max_context_size == 128000
    assert cfg.model.max_tokens == 32000


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


@pytest.mark.asyncio
async def test_end_to_end_original_frontend_json_completes_a_turn(
    tmp_path: Path,
) -> None:
    import openai

    fake = FakeUpstream()
    fake.add(
        "first_model",
        single_response(
            200,
            {
                "id": "chatcmpl-e2e",
                "object": "chat.completion",
                "created": 7,
                "model": "m-first_model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "e2e-ok"},
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
            times=None,
        ),
    )
    port = _free_port()
    _, middle_cfg = make_middle_config(
        tmp_path,
        {"first_model": make_provider("first_model", capabilities=["thinking"])},
        **default_settings(tmp_path, persist_state=False),
    )
    app = create_app(
        middle_cfg,
        transport=fake.asgi_transport(),
        actual_port=port,
        state_path=tmp_path / "state.json",
    )
    uv_config = uvicorn.Config(
        app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"
    )
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while time.time() < deadline:
        if server.started:
            break
        await asyncio.sleep(0.02)
    assert server.started, "middle uvicorn did not start"
    try:
        user_json = {
            "model": "auto",
            "capabilities": ["thinking"],
            "url": "http://127.0.0.1",
            "port": port,
            "type": "openai_legacy",
        }
        cfg, _ = config_mod._create_config(user_json)
        assert cfg.provider is not None
        assert cfg.provider.base_url == f"http://127.0.0.1:{port}"
        assert cfg.provider.api_key.get_secret_value() == "local"
        # Probe hit the real middle /models -> auto context length from providers.
        assert cfg.model.max_context_size == 128000
        assert cfg.model.max_tokens == 32000

        client = openai.AsyncOpenAI(
            api_key=cfg.provider.api_key.get_secret_value(),
            base_url=cfg.provider.base_url,
        )
        try:
            response = await client.chat.completions.create(
                model="auto",
                messages=[{"role": "user", "content": "hello e2e"}],
                stream=False,
            )
        finally:
            await client.close()
        assert response.choices[0].message.content == "e2e-ok"
        assert response.model == "auto"
        assert fake.count("first_model") == 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)
