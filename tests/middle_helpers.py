"""Shared test infrastructure for the kimix middle-end tests.

Provides config builders, a programmable fake ASGI upstream, and a streaming
ASGI transport (httpx's stock ``ASGITransport`` buffers the whole response,
which makes incremental-streaming / heartbeat / disconnect testing impossible).
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import orjson

from kimix.middle.config import MiddleConfig, load_middle_config
from kimix.middle.server import create_app

_SENTINEL = object()


class _QueueStream(httpx.AsyncByteStream):
    def __init__(self, queue: asyncio.Queue, task: asyncio.Task, complete: asyncio.Event) -> None:
        self._queue = queue
        self._task = task
        self._complete = complete

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while True:
            item = await self._queue.get()
            if item is _SENTINEL:
                break
            yield item

    async def aclose(self) -> None:
        if not self._complete.is_set():
            self._task.cancel()
        with contextlib.suppress(BaseException):
            await self._task


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """Like httpx.ASGITransport but streams response chunks as they are sent."""

    def __init__(self, app: Any, *, raise_app_exceptions: bool = True) -> None:
        self.app = app
        self.raise_app_exceptions = raise_app_exceptions

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": request.method,
            "headers": [(k.lower(), v) for (k, v) in request.headers.raw],
            "scheme": request.url.scheme,
            "path": request.url.path,
            "raw_path": request.url.raw_path.split(b"?")[0],
            "query_string": request.url.query,
            "server": (request.url.host, request.url.port or 80),
            "client": ("127.0.0.1", 12345),
            "root_path": "",
        }
        if not any(k == b"host" for k, _ in scope["headers"]):
            scope["headers"].append((b"host", request.url.netloc.encode("latin-1")))

        body = await request.aread()
        request_complete = False
        response_complete = asyncio.Event()
        response_started = asyncio.Event()
        queue: asyncio.Queue = asyncio.Queue()
        status_code: int | None = None
        response_headers: list[tuple[bytes, bytes]] = []

        async def receive() -> dict[str, Any]:
            nonlocal request_complete
            if not request_complete:
                request_complete = True
                return {"type": "http.request", "body": body, "more_body": False}
            await response_complete.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status_code, response_headers
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers = list(message.get("headers", []))
                response_started.set()
            elif message["type"] == "http.response.body":
                chunk = message.get("body", b"")
                more_body = message.get("more_body", False)
                if chunk:
                    queue.put_nowait(chunk)
                if not more_body:
                    queue.put_nowait(_SENTINEL)
                    response_complete.set()

        async def runner() -> None:
            try:
                await self.app(scope, receive, send)
            except asyncio.CancelledError:
                raise
            except Exception:
                if self.raise_app_exceptions:
                    queue.put_nowait(_SENTINEL)
                    response_complete.set()
                    response_started.set()
                    raise
                if status_code is None:
                    status_code = 500
                    response_headers.clear()
                    response_started.set()
                queue.put_nowait(_SENTINEL)
                response_complete.set()
            finally:
                if not response_complete.is_set():
                    queue.put_nowait(_SENTINEL)
                    response_started.set()
                    response_complete.set()

        task = asyncio.create_task(runner())
        await response_started.wait()
        if self.raise_app_exceptions and task.done() and task.exception() is not None:
            exc = task.exception()
            raise exc  # type: ignore[misc]
        return httpx.Response(
            status_code if status_code is not None else 500,
            headers=response_headers,
            stream=_QueueStream(queue, task, response_complete),
        )


@dataclass
class Script:
    status: int = 200
    json_body: Any = None
    raw_body: bytes | None = None
    headers: dict[str, str] = field(default_factory=dict)
    sse_chunks: list[Any] | None = None
    sse_generator: Callable[[], AsyncIterator[bytes]] | None = None
    hang: float = 0.0
    times: int | None = 1
    content_type: str | None = None


def single_response(
    status: int = 200,
    json_body: Any = None,
    headers: dict[str, str] | None = None,
    sse_chunks: list[Any] | None = None,
    *,
    raw_body: bytes | None = None,
    hang: float = 0.0,
    times: int | None = 1,
) -> Script:
    return Script(
        status=status,
        json_body=json_body,
        raw_body=raw_body,
        headers=dict(headers or {}),
        sse_chunks=sse_chunks,
        hang=hang,
        times=times,
    )


@dataclass
class RecordedRequest:
    alias: str
    host: str
    path: str
    headers: dict[str, str]
    body_json: Any
    raw_body: bytes
    timestamp: float

    @property
    def authorization(self) -> str | None:
        return self.headers.get("authorization")


class FakeUpstream:
    def __init__(self) -> None:
        self.scripts: dict[str, list[Script]] = {}
        self.requests: list[RecordedRequest] = []
        self._counts: dict[str, int] = {}
        self.cancelled: dict[str, int] = {}
        self.default_script = Script(
            status=500, json_body={"error": {"message": "no script configured"}}
        )

    def add(self, alias: str, script: Script | None = None, **kwargs: Any) -> Script:
        if script is None:
            script = Script(**kwargs)
        else:
            for key, value in kwargs.items():
                setattr(script, key, value)
        self.scripts.setdefault(alias, []).append(script)
        return script

    def push(self, alias: str, script: Script | None = None, **kwargs: Any) -> Script:
        if script is None:
            script = Script(**kwargs)
        return self.add(alias, script)

    def count(self, alias: str) -> int:
        return self._counts.get(alias, 0)

    def asgi_transport(self) -> StreamingASGITransport:
        return StreamingASGITransport(self.app)

    def _next_script(self, key: str) -> Script:
        candidates = self.scripts.get(key)
        if not candidates:
            return self.default_script
        script = candidates[0]
        if script.times is None:
            return script
        if script.times <= 1:
            candidates.pop(0)
        else:
            script.times -= 1
        return script

    async def app(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            return
        body = b""
        while True:
            message = await receive()
            if message["type"] == "http.request":
                body += message.get("body", b"")
                if not message.get("more_body", False):
                    break
            elif message["type"] == "http.disconnect":
                return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        host = headers.get("host", "")
        host_no_port = host.split(":", 1)[0]
        alias = host_no_port.split(".")[0] if host_no_port else ""
        body_json: Any = None
        if body:
            with contextlib.suppress(Exception):
                body_json = orjson.loads(body)
        self.requests.append(
            RecordedRequest(
                alias=alias,
                host=host,
                path=scope.get("path", ""),
                headers=headers,
                body_json=body_json,
                raw_body=body,
                timestamp=time.time(),
            )
        )
        self._counts[alias] = self._counts.get(alias, 0) + 1

        key = host_no_port if host_no_port in self.scripts else alias
        script = self._next_script(key)

        try:
            if script.hang > 0:
                await asyncio.sleep(script.hang)

            is_stream = script.sse_chunks is not None or script.sse_generator is not None
            if is_stream:
                response_headers = list(script.headers.items())
                has_ct = any(k.lower() == "content-type" for k in script.headers)
                if not has_ct:
                    response_headers.append(("content-type", "text/event-stream"))
                await send(
                    {
                        "type": "http.response.start",
                        "status": script.status,
                        "headers": [
                            (str(k).lower().encode("latin-1"), str(v).encode("latin-1"))
                            for k, v in response_headers
                        ],
                    }
                )
                if script.sse_generator is not None:
                    async for chunk in script.sse_generator():
                        data = chunk.encode("utf-8") if isinstance(chunk, str) else chunk
                        await send(
                            {"type": "http.response.body", "body": data, "more_body": True}
                        )
                else:
                    for item in script.sse_chunks or []:
                        delay = 0.0
                        payload = item
                        if isinstance(item, tuple):
                            payload, delay = item
                        if delay:
                            await asyncio.sleep(delay)
                        data = payload.encode("utf-8") if isinstance(payload, str) else payload
                        if data:
                            await send(
                                {"type": "http.response.body", "body": data, "more_body": True}
                            )
                await send({"type": "http.response.body", "body": b"", "more_body": False})
                return

            if script.raw_body is not None:
                payload_bytes = script.raw_body
            elif script.json_body is not None:
                payload_bytes = orjson.dumps(script.json_body)
            else:
                payload_bytes = b""
            response_headers = list(script.headers.items())
            has_ct = any(k.lower() == "content-type" for k in script.headers)
            if not has_ct:
                response_headers.append(("content-type", "application/json"))
            await send(
                {
                    "type": "http.response.start",
                    "status": script.status,
                    "headers": [
                        (str(k).lower().encode("latin-1"), str(v).encode("latin-1"))
                        for k, v in response_headers
                    ],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": payload_bytes,
                    "more_body": False,
                }
            )
        except asyncio.CancelledError:
            self.cancelled[alias] = self.cancelled.get(alias, 0) + 1
            raise


# ── config / app builders ───────────────────────────────────────────────────


def write_middle_config(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = Path(tmp_path) / "middle.json"
    path.write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
    return path


def make_provider(alias: str, **overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "type": "openai_legacy",
        "model": f"m-{alias}",
        "url": f"https://{alias}.test/v1",
        "api_key": f"sk-{alias}-0123456789",
        "max_context_size": 128000,
    }
    data.update(overrides)
    return data


def make_middle_config(
    tmp_path: Path, providers: dict[str, Any], **settings: Any
) -> tuple[Path, MiddleConfig]:
    data: dict[str, Any] = dict(providers)
    if settings:
        data["_middle"] = dict(settings)
    path = write_middle_config(tmp_path, data)
    config = load_middle_config(path)
    return path, config


def default_settings(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    settings: dict[str, Any] = {
        "persist_state": False,
        "state_path": str(Path(tmp_path) / "middle_state.json"),
    }
    settings.update(overrides)
    return settings


def build_app(
    config: MiddleConfig,
    fake_upstream: FakeUpstream,
    *,
    state_path: str | Path | None = None,
    **kwargs: Any,
):
    if state_path is None:
        state_path = Path(config.settings.state_path)
        if not state_path.is_absolute():
            state_path = Path(tempfile.mkdtemp(prefix="kimix_middle_test_")) / "state.json"
    return create_app(
        config,
        transport=fake_upstream.asgi_transport(),
        state_path=state_path,
        **kwargs,
    )


def middle_client(app: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=StreamingASGITransport(app=app),
        base_url="http://127.0.0.1:4098",
    )
