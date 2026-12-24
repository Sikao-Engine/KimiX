"""Tolerant SSE parsing and the streaming response generator."""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
import orjson
from starlette.responses import StreamingResponse

from .analyze import StreamAccumulator
from .errors import (
    ClassifiedError,
    FailKind,
    UpstreamIdleTimeout,
    classify_exception,
    classify_status_error,
    redact,
)
from .translate import (
    ThinkingSplitState,
    UpstreamProtocolError,
    is_emitted_chunk,
    translate_stream_chunk,
    translate_thinking_split,
)


@dataclass
class SSEEvent:
    event: str | None
    data: str


SSE_DONE = object()
_SKIP = object()


class UpstreamSSEError(Exception):
    """Raised when an upstream SSE event carries an error payload."""

    def __init__(self, payload: dict[str, Any], *, secrets: tuple[str, ...] = ()) -> None:
        self.payload = payload
        classified = classify_status_error(None, {}, payload, secrets=secrets)
        if (
            classified.kind == FailKind.DETERMINISTIC
            and classified.code is None
            and not classified.context_overflow
            and classified.unsupported_param is None
            and classified.reasoning_echo_hint is None
        ):
            classified = ClassifiedError(
                kind=FailKind.ROTATE_SERVER,
                status=None,
                code=classified.code,
                type=classified.type,
                message=classified.message,
                excerpt=classified.excerpt,
                retry_after_s=classified.retry_after_s,
                reasoning_echo_hint=classified.reasoning_echo_hint,
            )
        self.classified = classified
        super().__init__(classified.message)


class StreamProtocolError(Exception):
    def __init__(self, classified: ClassifiedError) -> None:
        self.classified = classified
        super().__init__(classified.message)

    @classmethod
    def server_error(cls, message: str) -> "StreamProtocolError":
        return cls(
            ClassifiedError(
                kind=FailKind.ROTATE_SERVER,
                status=None,
                message=message,
                excerpt=message,
            )
        )


class SSEDecoder:
    """Incremental tolerant SSE decoder (line-buffered, UTF-8 replace)."""

    def __init__(self) -> None:
        self._buf = b""
        self._event: str | None = None
        self._data_lines: list[str] = []
        self.comment_count = 0

    def _process_line(self, line: str) -> SSEEvent | None:
        if line == "":
            if self._data_lines or self._event is not None:
                event = SSEEvent(self._event, "\n".join(self._data_lines))
                self._event = None
                self._data_lines = []
                return event
            return None
        if line.startswith(":"):
            self.comment_count += 1
            return None
        field, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data_lines.append(value)
        elif field == "event":
            self._event = value
        # id / retry / unknown fields are ignored
        return None

    def feed(self, chunk: bytes) -> list[SSEEvent]:
        events: list[SSEEvent] = []
        if not chunk:
            return events
        self._buf += chunk
        while True:
            idx_n = self._buf.find(b"\n")
            idx_r = self._buf.find(b"\r")
            candidates = [x for x in (idx_n, idx_r) if x != -1]
            if not candidates:
                break
            idx = min(candidates)
            if self._buf[idx : idx + 1] == b"\r":
                if idx + 1 >= len(self._buf):
                    # Wait for the next byte to distinguish CR from CRLF.
                    break
                if self._buf[idx + 1 : idx + 2] == b"\n":
                    line_bytes = self._buf[:idx]
                    self._buf = self._buf[idx + 2 :]
                else:
                    line_bytes = self._buf[:idx]
                    self._buf = self._buf[idx + 1 :]
            else:
                line_bytes = self._buf[:idx]
                self._buf = self._buf[idx + 1 :]
            line = line_bytes.decode("utf-8", errors="replace")
            event = self._process_line(line)
            if event is not None:
                events.append(event)
        return events

    def finish(self) -> list[SSEEvent]:
        events: list[SSEEvent] = []
        if self._buf:
            remainder = self._buf.decode("utf-8", errors="replace")
            self._buf = b""
            for piece in remainder.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
                event = self._process_line(piece)
                if event is not None:
                    events.append(event)
        event = self._process_line("")
        if event is not None:
            events.append(event)
        return events


def _decode_event(event: SSEEvent, secrets: tuple[str, ...] = ()) -> Any:
    data = event.data
    if data is None:
        return _SKIP
    stripped = data.strip()
    if stripped == "":
        return _SKIP
    if stripped == "[DONE]":
        return SSE_DONE
    try:
        payload = orjson.loads(data)
    except Exception:
        return _SKIP
    if not isinstance(payload, dict):
        return _SKIP
    if payload.get("error") is not None:
        raise UpstreamSSEError(payload, secrets=secrets)
    return payload


async def iter_sse_payloads(
    byte_iter: AsyncIterator[bytes], *, secrets: tuple[str, ...] = ()
) -> AsyncIterator[Any]:
    decoder = SSEDecoder()
    async for chunk in byte_iter:
        if not chunk:
            continue
        for event in decoder.feed(chunk):
            item = _decode_event(event, secrets)
            if item is _SKIP:
                continue
            yield item
            if item is SSE_DONE:
                return
    for event in decoder.finish():
        item = _decode_event(event, secrets)
        if item is _SKIP:
            continue
        yield item
        if item is SSE_DONE:
            return


async def _anext_or_end(iterator: Any) -> tuple[bool, Any]:
    try:
        return True, await iterator.__anext__()
    except StopAsyncIteration:
        return False, None


async def iter_translated_events(
    runtime: Any,
    req_ctx: Any,
    opened: Any,
    provider: Any,
) -> AsyncIterator[dict[str, Any]]:
    from .translate import StreamState

    settings = runtime.settings
    state = StreamState(
        request_id_seed=req_ctx.request_id_seed,
        requested_model=req_ctx.requested_model,
        provider_alias=provider.alias,
    )
    byte_iter = runtime.upstream.iter_upstream_bytes(
        opened,
        idle_timeout_s=settings.idle_timeout_s,
        first_byte_timeout_s=settings.first_byte_timeout_s,
    )
    secrets = (provider.api_key,) if provider.api_key else ()
    split_state = ThinkingSplitState() if getattr(provider, "thinking_split", False) else None
    saw_emitted = False
    async for item in iter_sse_payloads(byte_iter, secrets=secrets):
        if item is SSE_DONE:
            state.done_seen = True
            break
        try:
            chunk = translate_stream_chunk(
                item,
                provider=provider,
                requested_model=req_ctx.requested_model,
                state=state,
            )
        except UpstreamProtocolError as exc:
            raise StreamProtocolError.server_error(str(exc)) from exc
        if split_state is not None:
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                content = delta.get("content")
                if isinstance(content, str) and content and not split_state.done:
                    reasoning, remaining = translate_thinking_split(split_state, content)
                    delta["content"] = remaining
                    if reasoning:
                        rkey = provider.reasoning_key
                        if rkey:
                            existing = delta.get(rkey)
                            delta[rkey] = (
                                (existing if isinstance(existing, str) else "") + reasoning
                            )
        if is_emitted_chunk(chunk):
            saw_emitted = True
        yield chunk
    if (
        not state.done_seen
        and not state.finish_seen
        and not state.usage_seen
        and not saw_emitted
    ):
        raise StreamProtocolError.server_error(
            "upstream stream ended without content, finish_reason or usage"
        )


def _classify_stream_exception(exc: BaseException, secrets: tuple[str, ...] = ()) -> ClassifiedError:
    if isinstance(exc, UpstreamSSEError):
        return exc.classified
    if isinstance(exc, StreamProtocolError):
        return exc.classified
    if isinstance(exc, UpstreamIdleTimeout):
        return ClassifiedError(
            kind=FailKind.ROTATE_TIMEOUT,
            message=str(exc) or "upstream stream timeout",
            excerpt=str(exc),
        )
    classified = classify_exception(exc)
    if classified.kind == FailKind.DETERMINISTIC:
        return ClassifiedError(
            kind=FailKind.ROTATE_SERVER,
            status=classified.status,
            code=classified.code,
            type=classified.type,
            message=redact(classified.message, secrets) or "upstream stream error",
            excerpt=redact(classified.excerpt, secrets),
        )
    if secrets:
        classified.message = redact(classified.message, secrets)
        classified.excerpt = redact(classified.excerpt, secrets)
    return classified


def build_streaming_response(
    runtime: Any,
    req_ctx: Any,
    opened: Any,
    provider: Any,
) -> StreamingResponse:
    settings = runtime.settings
    requested_model = req_ctx.requested_model

    async def generator():
        nonlocal opened, provider
        emitted = False
        switches = 0
        analyze_active = getattr(runtime, "analyzer", None) is not None
        accumulator = StreamAccumulator() if analyze_active else None
        analysis_finished = False

        def finish_analysis_ok(current_provider: Any) -> None:
            nonlocal analysis_finished
            if analysis_finished or not analyze_active:
                return
            analysis_finished = True
            analyze_ok = getattr(runtime, "analyze_ok", None)
            if analyze_ok is None or accumulator is None:
                return
            with contextlib.suppress(Exception):
                analyze_ok(
                    req_ctx,
                    message=accumulator.build_message(),
                    usage=accumulator.usage,
                    finish_reason=accumulator.finish_reason,
                    provider_alias=current_provider.alias
                    if hasattr(current_provider, "alias")
                    else getattr(provider, "alias", None),
                )

        def finish_analysis_error(error_kind: str | None) -> None:
            nonlocal analysis_finished
            if analysis_finished or not analyze_active:
                return
            analysis_finished = True
            analyze_error = getattr(runtime, "analyze_error", None)
            if analyze_error is None:
                return
            with contextlib.suppress(Exception):
                analyze_error(
                    req_ctx,
                    error_kind=error_kind,
                    provider_alias=getattr(provider, "alias", None),
                )

        try:
            while True:
                events = iter_translated_events(runtime, req_ctx, opened, provider)
                pending: asyncio.Task | None = None
                caught_exc: BaseException | None = None
                try:
                    while True:
                        if pending is None:
                            pending = asyncio.create_task(_anext_or_end(events))
                        timeout = (
                            settings.heartbeat_s
                            if settings.heartbeat_s and settings.heartbeat_s > 0
                            else None
                        )
                        if timeout is not None:
                            done, _ = await asyncio.wait({pending}, timeout=timeout)
                        else:
                            await asyncio.wait({pending})
                            done = {pending}
                        if not done:
                            yield b": keep-alive\n\n"
                            continue
                        ok, chunk = pending.result()
                        pending = None
                        if not ok:
                            break
                        if is_emitted_chunk(chunk):
                            emitted = True
                        if accumulator is not None:
                            with contextlib.suppress(Exception):
                                accumulator.feed(chunk)
                        analyze_chunk = getattr(runtime, "analyze_chunk", None)
                        if analyze_chunk is not None:
                            with contextlib.suppress(Exception):
                                analyze_chunk(req_ctx, chunk)
                        yield b"data: " + orjson.dumps(chunk) + b"\n\n"
                except (asyncio.CancelledError, GeneratorExit):
                    raise
                except Exception as exc:
                    caught_exc = exc
                finally:
                    if pending is not None and not pending.done():
                        pending.cancel()
                        with contextlib.suppress(BaseException):
                            await pending
                    elif pending is not None:
                        with contextlib.suppress(BaseException):
                            pending.result()
                    with contextlib.suppress(BaseException):
                        await events.aclose()

                if caught_exc is not None:
                    classified = _classify_stream_exception(
                        caught_exc, (provider.api_key,) if provider.api_key else ()
                    )
                    with contextlib.suppress(BaseException):
                        await runtime.upstream.close_opened(opened)
                    if not emitted and switches < 1:
                        switch_task = asyncio.create_task(
                            runtime.hot_switch_stream(
                                req_ctx, provider, classified, emitted=False
                            )
                        )
                        try:
                            while True:
                                hb_timeout = (
                                    settings.heartbeat_s
                                    if settings.heartbeat_s and settings.heartbeat_s > 0
                                    else None
                                )
                                if hb_timeout is not None:
                                    done, _ = await asyncio.wait(
                                        {switch_task}, timeout=hb_timeout
                                    )
                                else:
                                    await asyncio.wait({switch_task})
                                    done = {switch_task}
                                if not done:
                                    yield b": keep-alive\n\n"
                                    continue
                                nxt = switch_task.result()
                                break
                        except (asyncio.CancelledError, GeneratorExit):
                            if not switch_task.done():
                                switch_task.cancel()
                                with contextlib.suppress(BaseException):
                                    await switch_task
                            raise
                        if nxt is not None:
                            opened, provider = nxt
                            switches += 1
                            if accumulator is not None:
                                accumulator = StreamAccumulator()
                            continue
                        payload = runtime.stream_error_payload(
                            req_ctx, failed_provider=provider, classified=classified, emitted=False
                        )
                        finish_analysis_error(
                            getattr(classified.kind, "value", str(classified.kind))
                        )
                        yield b"data: " + orjson.dumps(payload) + b"\n\n"
                        yield b"data: [DONE]\n\n"
                        return
                    runtime.record_stream_attempt(
                        req_ctx, provider, classified, rotated=False, emitted=emitted
                    )
                    payload = runtime.stream_error_payload(
                        req_ctx, failed_provider=provider, classified=classified, emitted=emitted
                    )
                    finish_analysis_error(
                        getattr(classified.kind, "value", str(classified.kind))
                    )
                    yield b"data: " + orjson.dumps(payload) + b"\n\n"
                    yield b"data: [DONE]\n\n"
                    return
                break
            finish_analysis_ok(provider)
            yield b"data: [DONE]\n\n"
        except (asyncio.CancelledError, GeneratorExit):
            finish_analysis_error("cancelled")
            with contextlib.suppress(BaseException):
                await runtime.upstream.close_opened(opened)
            raise
        finally:
            with contextlib.suppress(BaseException):
                await runtime.upstream.close_opened(opened)

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
        "middle-provider": provider.alias,
        "middle-upstream-model": provider.model,
    }
    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers=headers,
    )
