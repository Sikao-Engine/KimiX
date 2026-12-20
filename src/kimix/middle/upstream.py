"""Upstream HTTP client management and open-ahead request API."""

from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
import orjson

from .config import MiddleConfig, ProviderConfig
from .errors import (
    ClassifiedError,
    FailKind,
    UpstreamIdleTimeout,
    classify_exception,
    classify_status_error,
    redact,
)

_MAX_ERROR_BODY_BYTES = 64 * 1024


@dataclass
class OpenedUpstream:
    provider: ProviderConfig
    response: httpx.Response | None = None
    stream_cm: Any = None
    body_bytes: bytes | None = None
    elapsed_ms: int = 0
    closed: bool = False

    async def aclose(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.stream_cm is not None:
            with contextlib.suppress(BaseException):
                await self.stream_cm.__aexit__(None, None, None)
        elif self.response is not None:
            with contextlib.suppress(BaseException):
                await self.response.aclose()


@dataclass
class UpstreamFailureInfo:
    classified: ClassifiedError
    status: int | None
    headers: dict[str, str] = field(default_factory=dict)
    elapsed_ms: int = 0


class UpstreamManager:
    def __init__(
        self,
        config: MiddleConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.config = config
        self.settings = config.settings
        self.transport = transport
        self._clients: dict[str, httpx.AsyncClient] = {}

    def _client_for(self, provider: ProviderConfig) -> httpx.AsyncClient:
        client = self._clients.get(provider.alias)
        if client is None:
            client = httpx.AsyncClient(
                transport=self.transport,
                follow_redirects=False,
                timeout=httpx.Timeout(
                    connect=self.settings.connect_timeout_s,
                    read=None,
                    write=30.0,
                    pool=None,
                ),
                limits=httpx.Limits(
                    max_connections=self.settings.max_connections,
                    max_keepalive_connections=self.settings.max_keepalive_connections,
                ),
            )
            self._clients[provider.alias] = client
        return client

    def _headers_for(self, provider: ProviderConfig, *, stream: bool) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {provider.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if provider.headers:
            headers.update(provider.headers)
        return headers

    async def open_chat(
        self,
        provider: ProviderConfig,
        body: dict[str, Any],
        *,
        stream: bool,
        first_byte_timeout_s: float,
    ) -> OpenedUpstream | UpstreamFailureInfo:
        started = time.monotonic()
        url = provider.url.rstrip("/") + "/chat/completions"
        payload = orjson.dumps(body)
        headers = self._headers_for(provider, stream=stream)
        client = self._client_for(provider)
        secret_list = (provider.api_key,)

        def _elapsed_ms() -> int:
            return int((time.monotonic() - started) * 1000)

        if stream:
            cm = client.stream("POST", url, headers=headers, content=payload)
            try:
                timeout = first_byte_timeout_s if first_byte_timeout_s and first_byte_timeout_s > 0 else None
                if timeout is not None:
                    response = await asyncio.wait_for(cm.__aenter__(), timeout=timeout)
                else:
                    response = await cm.__aenter__()
            except asyncio.CancelledError:
                with contextlib.suppress(BaseException):
                    await cm.__aexit__(None, None, None)
                raise
            except Exception as exc:
                with contextlib.suppress(BaseException):
                    await cm.__aexit__(None, None, None)
                classified = classify_exception(exc)
                classified.message = redact(classified.message, secret_list)
                classified.excerpt = redact(classified.excerpt, secret_list)
                if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                    classified = ClassifiedError(
                        kind=FailKind.ROTATE_TIMEOUT,
                        message="upstream first-byte timeout",
                        excerpt="",
                    )
                return UpstreamFailureInfo(
                    classified=classified,
                    status=None,
                    headers={},
                    elapsed_ms=_elapsed_ms(),
                )

            if response.status_code < 200 or response.status_code >= 300:
                body_bytes = b""
                try:
                    body_bytes = await asyncio.wait_for(response.aread(), timeout=10.0)
                except asyncio.CancelledError:
                    with contextlib.suppress(BaseException):
                        await cm.__aexit__(None, None, None)
                    raise
                except Exception:
                    body_bytes = b""
                finally:
                    with contextlib.suppress(BaseException):
                        await cm.__aexit__(None, None, None)
                if len(body_bytes) > _MAX_ERROR_BODY_BYTES:
                    body_bytes = body_bytes[:_MAX_ERROR_BODY_BYTES]
                classified = classify_status_error(
                    response.status_code,
                    response.headers,
                    body_bytes,
                    secrets=secret_list,
                )
                return UpstreamFailureInfo(
                    classified=classified,
                    status=response.status_code,
                    headers={k.lower(): v for k, v in response.headers.items()},
                    elapsed_ms=_elapsed_ms(),
                )

            return OpenedUpstream(
                provider=provider,
                response=response,
                stream_cm=cm,
                body_bytes=None,
                elapsed_ms=_elapsed_ms(),
            )

        # Non-streaming request.
        try:
            timeout = first_byte_timeout_s if first_byte_timeout_s and first_byte_timeout_s > 0 else None
            if timeout is not None:
                response = await asyncio.wait_for(
                    client.post(url, headers=headers, content=payload), timeout=timeout
                )
            else:
                response = await client.post(url, headers=headers, content=payload)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            classified = classify_exception(exc)
            classified.message = redact(classified.message, secret_list)
            classified.excerpt = redact(classified.excerpt, secret_list)
            if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
                classified = ClassifiedError(
                    kind=FailKind.ROTATE_TIMEOUT,
                    message="upstream request timeout",
                    excerpt="",
                )
            else:
                classified.message = redact(classified.message, secret_list)
                classified.excerpt = redact(classified.excerpt, secret_list)
            return UpstreamFailureInfo(
                classified=classified,
                status=None,
                headers={},
                elapsed_ms=_elapsed_ms(),
            )

        if response.status_code < 200 or response.status_code >= 300:
            classified = classify_status_error(
                response.status_code,
                response.headers,
                response.content,
                secrets=secret_list,
            )
            return UpstreamFailureInfo(
                classified=classified,
                status=response.status_code,
                headers={k.lower(): v for k, v in response.headers.items()},
                elapsed_ms=_elapsed_ms(),
            )

        return OpenedUpstream(
            provider=provider,
            response=response,
            stream_cm=None,
            body_bytes=response.content,
            elapsed_ms=_elapsed_ms(),
        )

    async def close_opened(self, opened: OpenedUpstream | None) -> None:
        if opened is None:
            return
        await opened.aclose()

    async def aclose(self) -> None:
        for client in list(self._clients.values()):
            with contextlib.suppress(BaseException):
                await client.aclose()
        self._clients.clear()

    async def iter_upstream_bytes(
        self,
        opened: OpenedUpstream,
        *,
        idle_timeout_s: float,
        first_byte_timeout_s: float,
    ) -> AsyncIterator[bytes]:
        if opened.response is None:
            return
        aiter = opened.response.aiter_bytes().__aiter__()
        first = True
        try:
            while True:
                if first:
                    timeout = first_byte_timeout_s if first_byte_timeout_s and first_byte_timeout_s > 0 else None
                else:
                    timeout = idle_timeout_s if idle_timeout_s and idle_timeout_s > 0 else None
                try:
                    if timeout is not None:
                        chunk = await asyncio.wait_for(aiter.__anext__(), timeout=timeout)
                    else:
                        chunk = await aiter.__anext__()
                except StopAsyncIteration:
                    return
                except (asyncio.TimeoutError, TimeoutError) as exc:
                    raise UpstreamIdleTimeout(
                        "upstream stream idle timeout"
                        if not first
                        else "upstream first-byte timeout"
                    ) from exc
                first = False
                yield chunk
        finally:
            with contextlib.suppress(BaseException):
                await self.close_opened(opened)


def redacted_excerpt(text: str, secret: str | None = None) -> str:
    return redact(text, (secret,) if secret else ())


__all__ = [
    "OpenedUpstream",
    "UpstreamFailureInfo",
    "UpstreamManager",
    "redacted_excerpt",
    "orjson",
]
