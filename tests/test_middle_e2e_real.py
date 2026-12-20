"""Opt-in real-provider end-to-end test (never runs in normal CI).

Gated by ``KIMIX_E2E_REAL_PROVIDER=1`` and the presence of
``D:/cmdcode2.json``.  Skips cleanly otherwise.
"""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
from pathlib import Path

import httpx
import orjson
import pytest
import uvicorn


def _free_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _extract_accounts(path: Path) -> list[dict]:
    try:
        data = orjson.loads(path.read_bytes())
    except Exception:
        return []
    accounts: list[dict] = []
    seen_keys: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            key = node.get("api_key")
            url = node.get("base_url") or node.get("url")
            model = node.get("model") or node.get("model_name")
            if (
                isinstance(key, str)
                and key
                and isinstance(url, str)
                and url
                and isinstance(model, str)
                and model
                and key not in seen_keys
            ):
                seen_keys.add(key)
                accounts.append({"api_key": key, "url": url, "model": model})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(data)
    return accounts


async def _chat(port: int, messages: list[dict], user: str) -> httpx.Response:
    async with httpx.AsyncClient(timeout=90.0) as client:
        return await client.post(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            json={
                "model": "auto",
                "user": user,
                "stream": False,
                "messages": messages,
            },
        )


@pytest.mark.asyncio
async def test_real_provider_failover_e2e(tmp_path: Path) -> None:
    if os.environ.get("KIMIX_E2E_REAL_PROVIDER") != "1":
        pytest.skip("set KIMIX_E2E_REAL_PROVIDER=1 to run the real-provider e2e")
    creds_path = Path("D:/cmdcode2.json")
    if not creds_path.exists():
        pytest.skip("D:/cmdcode2.json not present; skipping real-provider e2e")
    accounts = _extract_accounts(creds_path)
    if len(accounts) < 2:
        pytest.skip(
            "D:/cmdcode2.json does not contain two provider accounts with url/model/api_key"
        )

    from kimix.middle.config import load_middle_config
    from kimix.middle.server import create_app

    state_path = tmp_path / "real_state.json"

    def _write_config(first_key: str) -> Path:
        config_path = tmp_path / "real_middle.json"
        data = {
            "first_model": {
                "type": "openai_legacy",
                "model": accounts[0]["model"],
                "url": accounts[0]["url"],
                "api_key": first_key,
                "max_context_size": 128000,
                "capabilities": ["thinking"],
            },
            "second_model": {
                "type": "openai_legacy",
                "model": accounts[1]["model"],
                "url": accounts[1]["url"],
                "api_key": accounts[1]["api_key"],
                "max_context_size": 128000,
                "capabilities": ["thinking"],
            },
            "_middle": {
                "host": "127.0.0.1",
                "persist_state": False,
                "state_path": str(state_path),
                "cooldown_base_s": 5,
            },
        }
        config_path.write_bytes(orjson.dumps(data))
        return config_path

    def _start(config_path: Path):
        config = load_middle_config(config_path)
        port = _free_port()
        app = create_app(config, actual_port=port, state_path=state_path)
        server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"
            )
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 10
        while time.time() < deadline and not server.started:
            time.sleep(0.02)
        if not server.started:
            raise RuntimeError("middle uvicorn failed to start")
        return server, thread, port

    messages = [{"role": "user", "content": "Reply with the single word: pong"}]
    server, thread, port = _start(_write_config(accounts[0]["api_key"]))
    try:
        try:
            response = await _chat(port, messages, "real-e2e-session")
        except Exception as exc:
            pytest.fail(f"real provider network unavailable: {exc}")
        if response.status_code != 200:
            pytest.fail(
                f"real provider turn failed: HTTP {response.status_code}: {response.text[:500]}"
            )
        first_provider = response.headers.get("middle-provider")
        body = response.json()
        assert body["choices"] and body["choices"][0]["message"].get("content")
        messages.append(body["choices"][0]["message"])
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    # Replace the first alias key with a dead key and continue the same history.
    server2, thread2, port2 = _start(_write_config("sk-dead-key-0000000000000000"))
    try:
        try:
            response2 = await _chat(port2, messages, "real-e2e-session")
        except Exception as exc:
            pytest.fail(f"real provider network unavailable on retry: {exc}")
        if response2.status_code != 200:
            pytest.fail(
                f"failover turn failed: HTTP {response2.status_code}: {response2.text[:500]}"
            )
        second_provider = response2.headers.get("middle-provider")
        assert second_provider == "second_model"
        if first_provider == "second_model":
            # The first turn already landed on second_model; failover is still proven
            # by the dead first key being skipped.
            assert second_provider == "second_model"
        else:
            assert second_provider != first_provider
    finally:
        server2.should_exit = True
        thread2.join(timeout=10)
