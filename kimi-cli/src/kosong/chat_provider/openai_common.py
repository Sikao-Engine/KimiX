from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import os
import ssl
import sys
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard, cast

lazy import certifi
lazy import httpx
lazy import httpx2
lazy import openai
import orjson
import regex as re
lazy from openai import AsyncOpenAI, AsyncStream, OpenAIError
lazy from openai.types import ReasoningEffort
lazy from openai.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionToolParam,
)
lazy from openai.types.completion_usage import CompletionUsage
from pydantic import BaseModel, ValidationError
from typing_extensions import TypedDict

from kosong.chat_provider import (
    DEFAULT_MAX_RETRIES,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    ChatProviderError,
    StreamedMessagePart,
    ThinkingEffort,
    TokenUsage,
    convert_httpx_error,
)
from kosong.contrib.chat_provider.common import BaseStreamedMessage, StallWatch
from kosong.message import (
    ContentPart,
    TextPart,
    ThinkPart,
    ToolCall,
    ToolCallPart,
)
from kosong.tooling import Tool
from kosong.utils.jsonschema import JsonDict, ensure_array_items


class CommonGenerationKwargs(TypedDict, total=False):
    """Shared generation kwargs for OpenAI-compatible chat providers.

    Provider-specific ``GenerationKwargs`` TypedDicts can extend this to
    inherit the common fields while adding their own proprietary ones.
    """

    max_tokens: int | None
    max_completion_tokens: int | None
    temperature: float | None
    top_p: float | None


# Safe upper bound for ``max_tokens`` / ``max_completion_tokens`` in
# OpenAI-compatible APIs.  Some backends (e.g. Moonshot) accept up to
# ~393k, while others have lower caps.  384k is generous enough to
# prevent "think-only" errors (token budget exhaustion during reasoning)
# while remaining well within the limits of every mainstream API.
_MAX_OUTPUT_TOKENS = 384_000


def clamp_max_tokens(kwargs: dict[str, Any]) -> None:
    """Clamp output-token budgets in *kwargs* to a safe upper bound.

    Covers ``max_tokens`` (the legacy field),
    ``max_completion_tokens`` (the modern field recommended for reasoning
    models), and ``max_output_tokens`` (used by the OpenAI Responses API).
    The ``llm.py`` layer may default these to the model's total
    context size (which can be 1 M+ tokens), but the API's output budget
    is typically capped far below that.  Sending an over-large value
    causes a ``400 BadRequest``.
    """
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        raw = kwargs.get(key)
        if raw is not None and raw > _MAX_OUTPUT_TOKENS:
            kwargs[key] = _MAX_OUTPUT_TOKENS


_SSL_CONTEXT: ssl.SSLContext | None = None


def _get_ssl_context() -> ssl.SSLContext:
    """Cached SSL context to avoid repeated CA bundle loading on client re-creation."""
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        _SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
    return _SSL_CONTEXT


def create_openai_client(
    *,
    api_key: str | None,
    base_url: str | None,
    client_kwargs: Mapping[str, Any],
) -> AsyncOpenAI:
    kwargs = dict(client_kwargs)
    if "http_client" not in kwargs:
        kwargs["http_client"] = httpx.AsyncClient(verify=_get_ssl_context())
    return AsyncOpenAI(api_key=api_key, base_url=base_url, **kwargs)


_CLIENT_CLOSE_TASKS: set[asyncio.Task[None]] = set()


def _on_close_task_done(task: asyncio.Task[None]) -> None:
    _CLIENT_CLOSE_TASKS.discard(task)
    if task.cancelled():
        return
    with contextlib.suppress(Exception):
        task.exception()


async def _drain_awaitable(awaitable: Awaitable[object]) -> None:
    try:
        await asyncio.wait_for(awaitable, timeout=5.0)
    except TimeoutError:
        return
    except asyncio.CancelledError:
        # Outer task was cancelled (e.g. during event-loop shutdown).
        # Swallow silently — the OS will reclaim the sockets.
        return
    except RuntimeError as exc:
        # On Windows/Python 3.14, closing an httpx.AsyncClient whose
        # underlying transports were bound to a now-closed ProactorEventLoop
        # raises RuntimeError('Event loop is closed').  Swallow it — the OS
        # will reclaim the socket.
        if "Event loop is closed" in str(exc):
            return
        raise
    except Exception:
        return


def close_openai_client(client: AsyncOpenAI) -> None:
    """Schedule an async close of the given AsyncOpenAI client.

    ``AsyncOpenAI.close()`` is always a callable that returns an awaitable,
    so we skip the ``getattr`` / ``callable`` / ``isawaitable`` guards.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No event loop running.  The client's original loop is gone.
        # Creating a new loop to close it will fail for any transport
        # bound to the old loop (ProactorEventLoop on Windows raises
        # RuntimeError('Event loop is closed')).  Just abandon the
        # client — the OS will clean up the sockets on process exit.
        #
        # Resolve the loop *before* calling ``client.close()``: every SDK
        # ``close()`` is a coroutine function, and creating the coroutine only
        # to drop it leaks ``RuntimeWarning: coroutine 'AsyncAPIClient.close'
        # was never awaited`` (openai 3.x renamed the class; the warning fires
        # at GC time).
        return
    try:
        result = client.close()
    except Exception:
        return
    # Loop is running but we're in a sync context (e.g. on_retryable_error).
    # Create a task and keep a strong reference so it can run to completion.
    task = loop.create_task(_drain_awaitable(cast(Awaitable[object], result)))
    _CLIENT_CLOSE_TASKS.add(task)
    task.add_done_callback(_on_close_task_done)


def _is_shared_async_http_client(value: object) -> bool:
    """Whether *value* is an injectable async http client for the OpenAI SDK.

    The openai SDK 3.x is built on ``httpx2`` but still accepts the legacy
    ``httpx.AsyncClient`` as ``http_client``; either one can be shared between
    wrappers, so both must be recognised before deciding to close a client.
    """
    return isinstance(value, (httpx.AsyncClient, httpx2.AsyncClient))


def close_replaced_openai_client(client: AsyncOpenAI, *, client_kwargs: Mapping[str, Any]) -> None:
    """
    Close a replaced OpenAI client unless it would close a shared external http client.

    When callers pass `http_client=...` to `AsyncOpenAI`, multiple wrappers may share the same
    ``httpx.AsyncClient`` / ``httpx2.AsyncClient``. Closing the replaced wrapper would also
    close that shared client and break the new wrapper immediately.
    """
    shared_http_client = client_kwargs.get("http_client")
    if _is_shared_async_http_client(shared_http_client) and getattr(
        client, "_client", None
    ) is shared_http_client:
        return
    close_openai_client(client)


def convert_error(error: OpenAIError | httpx.HTTPError) -> ChatProviderError:
    # httpx errors may leak through the OpenAI SDK during streaming;
    # delegate to the shared converter.
    if isinstance(error, httpx.HTTPError):
        return convert_httpx_error(error)
    # OpenAI SDK errors — check subclasses before parents to avoid
    # misclassification (e.g. APITimeoutError inherits APIConnectionError).
    match error:
        case openai.APIStatusError():
            response_headers = error.response.headers
            req_id = response_headers.get("x-request-id")
            return APIStatusError(
                error.status_code,
                error.message,
                request_id=req_id,
                headers=response_headers,
            )
        case openai.APITimeoutError():
            return APITimeoutError(error.message)
        case openai.APIConnectionError():
            return APIConnectionError(error.message)
        case openai.APIError() if type(error) is openai.APIError and error.body is None:
            # Base APIError with no body indicates a transport-layer failure
            # (e.g. "Network connection lost." during streaming).  SSE error
            # events from the server carry a body dict and should fall through
            # to the default case instead.
            return _classify_base_api_error(error.message)
        case openai.APIError() if _is_stream_truncation_error(error.message):
            # SSE error payloads that describe the upstream model stream ending
            # before a terminal chunk (e.g. "Upstream stream ended before
            # terminal chunk") are transport truncations, not server business
            # errors.  Classify them as retryable APIConnectionError so a
            # mid-reasoning cut does not abort the whole agent turn.
            return APIConnectionError(error.message)
        case _:
              return ChatProviderError(f"Error: {error}")


def convert_invalid_json_error(exc: json.JSONDecodeError) -> APIConnectionError:
    """Map a JSON decode failure on a *successful* HTTP response to a retryable
    :class:`APIConnectionError`.

    A glitching backend can answer a 200 request with a body that is not valid
    JSON (truncated mid-object, prose, HTML error page).  The SDKs surface this
    as a raw ``json.JSONDecodeError`` (or ``orjson.JSONDecodeError``, which
    subclasses it), which the agent loop does not understand — it escapes the
    retry machinery and aborts the whole turn.  The body *did* arrive, so
    retrying the step is a reasonable recovery.
    """
    return APIConnectionError(f"Backend returned invalid JSON ({exc})")


_MISSING_REASONING_CONTENT_RE = re.compile(
    r"reasoning_content\s+in\s+the\s+thinking\s+mode\s+must\s+be\s+passed\s+back\s+to\s+the\s+api",
    re.IGNORECASE,
)


def _is_missing_reasoning_content_error(error: openai.APIStatusError) -> bool:
    """Detect the Moonshot/Kimi 400 when thinking-mode reasoning_content is omitted."""
    if error.status_code != 400:
        return False
    # Backends vary in whether they quote `reasoning_content` with backticks.
    message = (error.message or "").replace("`", "")
    return bool(_MISSING_REASONING_CONTENT_RE.search(message))


def maybe_log_reasoning_content_error(
    error: OpenAIError | httpx.HTTPError,
    *,
    provider_name: str,
    model: str,
    messages: Sequence[Any],
    generation_kwargs: Mapping[str, Any],
) -> None:
    """Log details of a missing-reasoning_content 400 to ./error.log.

    This is a debugging aid for the specific Moonshot/Kimi-compatible backend
    error that occurs when thinking mode is enabled but a previous assistant
    reasoning block was not passed back in the request messages.
    """
    if not isinstance(error, openai.APIStatusError):
        return
    if not _is_missing_reasoning_content_error(error):
        return

    log_path = Path("error.log")
    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "provider": provider_name,
        "model": model,
        "error": {
            "status_code": error.status_code,
            "message": error.message,
            "code": getattr(error, "code", None),
            "type": getattr(error, "type", None),
            "body": error.body,
        },
        "messages": list(messages),
        "generation_kwargs": dict(generation_kwargs),
    }
    try:
        with log_path.open("a", encoding="utf-8") as f:
            f.write(orjson.dumps(entry, default=str).decode() + "\n")
    except Exception:
        # Logging is best-effort; never let it break the actual error handling.
        pass


_NETWORK_RE = re.compile(r"network|connection|connect|disconnect", re.IGNORECASE)
_TIMEOUT_RE = re.compile(r"timed?\s*out|timeout|deadline", re.IGNORECASE)

# Error messages from OpenAI-compatible gateways that mean the upstream model
# stream ended before a terminal chunk (e.g. Command Code / aggregator backends
# that proxy DeepSeek/etc. and cut the SSE stream mid-reasoning). These are
# transport-level truncations: retrying the request (ideally with a lower /
# capped output budget) is the correct recovery, so classify them as
# ``APIConnectionError`` instead of leaving them as a fatal
# ``ChatProviderError`` that aborts the whole agent turn mid-reasoning.
_STREAM_TRUNCATION_RE = re.compile(
    r"stream ended before terminal chunk|upstream stream ended|stream\s+ended\s+before",
    re.IGNORECASE,
)


def _is_stream_truncation_error(message: object) -> bool:
    return isinstance(message, str) and bool(_STREAM_TRUNCATION_RE.search(message))


class _TolerantSSEDecoder:
    """Minimal SSE decoder for OpenAI-compatible chat streams.

    The openai SDK's ``SSEDecoder`` / ``ServerSentEvent.json()`` aborts the
    entire stream on the first event whose ``data:`` payload is empty or not
    valid JSON.  Some backends (observed with Moonshot/Kimi during long
    compaction requests) emit such keep-alive events mid-stream, which turns a
    healthy response into a ``orjson.JSONDecodeError``.  This decoder only
    extracts ``event`` / ``data`` fields and leaves payload interpretation to
    the caller, so unparsable events can be skipped instead of killing the
    response.
    """

    __slots__ = ("_data", "_event")

    def __init__(self) -> None:
        self._data: list[str] = []
        self._event: str | None = None

    def feed_block(self, block: bytes) -> Iterator[tuple[str | None, str]]:
        """Decode one blank-line-terminated SSE block into ``(event, data)`` pairs."""
        for raw_line in block.splitlines():
            line = raw_line.decode("utf-8")
            if not line:
                # Blank line: flush the accumulated event (if any).
                if not self._data and self._event is None:
                    continue
                event = self._event
                payload = "\n".join(self._data)
                self._data = []
                self._event = None
                yield event, payload
                continue
            if line.startswith(":"):
                # SSE comments (e.g. keep-alives) carry no payload.
                continue
            field, _, value = line.partition(":")
            if value.startswith(" "):
                value = value[1:]
            if field == "data":
                self._data.append(value)
            elif field == "event":
                self._event = value
            # ``id`` / ``retry`` are not needed for chat completions; ignored.


async def _iter_sse_events(
    response: httpx.Response,
    *,
    watch: StallWatch | None = None,
) -> AsyncIterator[tuple[str | None, str]]:
    """Iterate SSE ``(event, data)`` pairs from an httpx streaming response.

    Handles events split across arbitrary network chunks and multiple events
    per chunk, mirroring the openai SDK's ``SSEDecoder`` behavior without ever
    raising on empty/whitespace ``data:`` payloads.

    When *watch* is given, :meth:`StallWatch.touch` is called for every chunk
    of raw bytes received from the wire — including SSE comments and empty
    keep-alive events. This is the liveness signal that lets the stream-stall
    watchdog distinguish a healthy-but-slow backend (keep-alives flowing while
    the model thinks) from a genuinely dead connection.
    """
    decoder = _TolerantSSEDecoder()
    buffer = b""
    async for chunk in response.aiter_bytes():
        if watch is not None:
            watch.touch()
        for line in chunk.splitlines(keepends=True):
            buffer += line
            if buffer.endswith((b"\r\r", b"\n\n", b"\r\n\r\n")):
                for event in decoder.feed_block(buffer):
                    yield event
                buffer = b""
    if buffer:
        for event in decoder.feed_block(buffer):
            yield event


def _is_object_mapping(data: object) -> TypeGuard[Mapping[str, object]]:
    """Return True if *data* is a JSON object (dict with object values)."""
    return isinstance(data, dict)


# OpenAI's ChatCompletionChunk.Choice only accepts these finish_reason values.
# Some OpenAI-compatible backends (observed with Moonshot/Kimi during tool calls)
# emit non-standard values such as ``unexpected_state``; normalize those to
# ``None`` so the stream can continue instead of raising a pydantic validation
# error.
_VALID_FINISH_REASONS = frozenset(
    {"stop", "length", "tool_calls", "content_filter", "function_call"}
)


def _normalize_unknown_finish_reason(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Replace unknown ``finish_reason`` strings in *payload* with ``None``.

    The returned mapping is a shallow copy only when mutation is required;
    otherwise the original mapping is returned unchanged.
    """
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return payload
    mutated = False
    new_choices: list[object] = []
    for choice in choices:
        if not isinstance(choice, dict):
            new_choices.append(choice)
            continue
        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str) and finish_reason not in _VALID_FINISH_REASONS:
            if not mutated:
                # First mutation: copy the payload and previous choices.
                new_payload = dict(payload)
                new_payload["choices"] = new_choices[:]
                payload = new_payload
                mutated = True
            cast("dict[str, object]", choice)["finish_reason"] = None
        new_choices.append(choice)
    if mutated:
        cast("dict[str, object]", payload)["choices"] = new_choices
    return payload


async def _iter_tolerant_chunks(
    stream: AsyncStream[Any],
    *,
    watch: StallWatch | None = None,
) -> AsyncIterator[ChatCompletionChunk]:
    """Iterate an OpenAI ``AsyncStream``, skipping SSE events with invalid JSON.

    Some OpenAI-compatible backends (observed with Moonshot/Kimi during long
    compaction requests) emit keep-alive SSE events whose ``data:`` payload is
    empty or otherwise not valid JSON.  The openai SDK's own
    ``AsyncStream.__stream__`` calls ``json.loads`` on every such event and
    raises ``orjson.JSONDecodeError`` (when using ``orjson``), aborting the whole
    response.  This
    re-implements the same chunk-processing loop (including ``[DONE]`` and
    error-payload handling) over the underlying httpx response with a tolerant
    JSON step, so malformed keep-alive events are skipped instead of killing
    the stream.

    The optional *watch* is the stream-liveness signal (see
    :class:`~kosong.contrib.chat_provider.common.StallWatch`): it is fed with
    every received byte chunk so the stall watchdog can tell a healthy
    keep-alive stream from a dead connection.
    """
    response = stream.response
    try:
        async for _event, data in _iter_sse_events(response, watch=watch):
            if data.startswith("[DONE]"):
                break
            try:
                payload: object = orjson.loads(data)
            except orjson.JSONDecodeError:
                # Keep-alive / empty data event — nothing to parse, skip it.
                continue
            if not _is_object_mapping(payload):
                # Malformed payload — skip rather than abort the whole stream.
                continue
            if payload.get("error"):
                error = payload.get("error")
                message: object | None = None
                if _is_object_mapping(error):
                    message = error.get("message")
                if not isinstance(message, str):
                    message = "An error occurred during streaming"
                if _is_stream_truncation_error(message):
                    # Transport-level truncation from the upstream model stream
                    # (e.g. "Upstream stream ended before terminal chunk").
                    # Classify as a retryable connection error so the caller can
                    # retry instead of aborting the whole agent turn mid-thought.
                    raise APIConnectionError(message)
                raise openai.APIError(
                    message=message,
                    request=response.request,
                    body=payload["error"],
                )
            payload = _normalize_unknown_finish_reason(cast(Mapping[str, object], payload))
            try:
                yield ChatCompletionChunk.model_validate(payload)
            except ValidationError as exc:
                # Provide a concise backend-facing error instead of the full
                # pydantic traceback. Re-raise only the first issue to keep the
                # message short and actionable.
                first_error = exc.errors()[0] if exc.errors() else {"loc": ()}
                loc = ".".join(str(part) for part in first_error.get("loc", ()))
                msg = first_error.get("msg", "invalid response chunk")
                if loc:
                    raise ChatProviderError(
                        f"Backend returned an invalid chat stream chunk at {loc}: {msg}"
                    ) from exc
                raise ChatProviderError(
                    f"Backend returned an invalid chat stream chunk: {msg}"
                ) from exc
    finally:
        await response.aclose()


def _classify_base_api_error(message: str) -> ChatProviderError:
    """Heuristically map an ``openai.APIError`` message to a retryable error type.

    Timeout patterns are checked first because a message like
    "connection timed out" should be classified as a timeout, not a
    connection error.
    """
    if _TIMEOUT_RE.search(message):
        return APITimeoutError(message)
    if _NETWORK_RE.search(message):
        return APIConnectionError(message)
    return ChatProviderError(f"Error: {message}")


def clamp_thinking_effort(
    effort: ThinkingEffort,
    supported: set[ThinkingEffort] | None,
) -> ThinkingEffort:
    """Clamp a thinking effort to the highest level accepted by the model.

    ``off`` is always returned unchanged because it disables thinking rather
    than selecting an effort rank. When ``supported`` is ``None`` or includes
    the requested effort, the effort passes through unchanged. Otherwise the
    highest supported non-off level is chosen, falling back to ``high`` when
    nothing else is available.
    """
    if effort == "off":
        return effort
    if supported is None:
        return effort
    if effort in supported:
        return effort
    # Fall back to the highest supported non-off level.
    for candidate in ("max", "xhigh", "high", "medium", "low"):
        if candidate in supported:
            return candidate  # type: ignore[return-value]
    return "high"


def thinking_effort_to_reasoning_effort(effort: ThinkingEffort) -> ReasoningEffort:
    if effort == "off":
        return None
    return str(effort)


def reasoning_effort_to_thinking_effort(effort: ReasoningEffort) -> ThinkingEffort:
    match effort:
        case "low" | "minimal":
            return "low"
        case "medium":
            return "medium"
        case "high":
            return "high"
        case "xhigh":
            return "xhigh"
        case "max":
            return "max"
        case "none" | None:
            return "off"


def tool_to_openai(tool: Tool) -> ChatCompletionToolParam:
    """Convert a single tool to OpenAI tool format."""
    # simply `model_dump` because the `Tool` type is OpenAI-compatible
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


# ---------------------------------------------------------------------------
# Gemini schema compatibility
# ---------------------------------------------------------------------------

#: Hosts that serve Gemini directly (the native ``google_genai`` endpoint and
#: Vertex AI). Requests to these inherit Gemini's protobuf ``Schema``
#: restrictions regardless of which client/wire format reaches them.
_GEMINI_BASE_URL_HINTS: tuple[str, ...] = (
    "gemini",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
)

#: Documented Gemini placeholder for function calls that were not produced by
#: Gemini itself (e.g. legacy sessions or cross-provider history). It skips
#: signature validation without inventing a cryptographic signature.
GEMINI_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"


def looks_like_gemini_backend(model: str | None, base_url: str | None) -> bool:
    """Best-effort detection of a Gemini-backed OpenAI-compatible endpoint.

    Gemini's tool-schema validation is stricter than every other mainstream
    provider (see :func:`kosong.utils.jsonschema.ensure_array_items`), and it is
    reachable through more than one door: the native ``google_genai`` provider,
    Google's OpenAI-compatible endpoint, and third-party gateways/proxies that
    translate OpenAI requests into ``GenerateContentRequest``. The proxies are
    indistinguishable from any other OpenAI-compatible endpoint except by model
    name and URL, so both are inspected:

    - the model name contains ``gemini`` (e.g. ``gemini-2.5-pro``,
      ``models/gemini-3-pro``, ``google/gemini-4-hydrogen``);
    - the base URL points at Gemini (``generativelanguage.googleapis.com``,
      ``aiplatform.googleapis.com``) or says ``gemini`` itself.

    Callers may always override the guess explicitly.
    """
    if "gemini" in (model or "").lower():
        return True
    base_url_lower = (base_url or "").lower()
    return any(hint in base_url_lower for hint in _GEMINI_BASE_URL_HINTS)


def tool_to_openai_gemini(tool: Tool) -> ChatCompletionToolParam:
    """Convert a tool to OpenAI tool format with Gemini-compatible schemas.

    Gemini rejects ``GenerateContent`` requests whose array schemas omit
    ``items`` (``...any_of[0].items: missing field.``), which is exactly what
    Pydantic emits for tuple parameters. Everything else is forwarded verbatim.
    """
    converted = tool_to_openai(tool)
    parameters = converted["function"].get("parameters")
    if isinstance(parameters, dict):
        converted["function"]["parameters"] = ensure_array_items(cast(JsonDict, parameters))
    return converted


def apply_generation_kwargs(self: Any, *, attr: str = "_generation_kwargs", **kwargs: Any) -> Any:
    """Copy *self* with updated generation kwargs.

    This is the shared implementation of the ``with_generation_kwargs``
    pattern used across all chat providers.  Returns a shallow copy of
    *self* whose *attr* dict is a deep copy of the original, merged with
    *kwargs*.
    """
    new_self = copy.copy(self)
    new_kwargs = copy.deepcopy(getattr(self, attr))
    new_kwargs.update(kwargs)
    setattr(new_self, attr, new_kwargs)
    return new_self


class OpenAICompatibleProviderMixin:
    """Mix-in for any chat provider backed by an ``AsyncOpenAI`` client.

    Provides canonical implementations of :meth:`on_retryable_error` and
    :meth:`model_parameters`, plus a helper to initialise the client during
    ``__init__``.

    Subclasses must store generation kwargs in ``self._generation_kwargs``
    (the standard pattern across all providers).
    """

    def _init_openai_client(
        self,
        *,
        api_key: str | None,
        base_url: str | None,
        client_kwargs: Mapping[str, Any],
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url
        self._client_kwargs: dict[str, Any] = dict(client_kwargs)
        # Apply a default SDK-level retry budget for transient errors such as
        # 429 Rate Limit and 5xx server errors.  Callers may override this by
        # passing ``max_retries`` explicitly in ``client_kwargs``.
        self._client_kwargs.setdefault("max_retries", DEFAULT_MAX_RETRIES)
        self._client_instance: AsyncOpenAI | None = None

    @property
    def client(self) -> AsyncOpenAI:
        """Lazily construct the underlying ``AsyncOpenAI`` client on first use."""
        if self._client_instance is None:
            self._client_instance = create_openai_client(
                api_key=self._api_key,
                base_url=self._base_url,
                client_kwargs=self._client_kwargs,
            )
        return self._client_instance

    @client.setter
    def client(self, value: AsyncOpenAI) -> None:
        self._client_instance = value

    def on_retryable_error(self, error: BaseException) -> bool:
        old_client = self.client
        # Read api_key from the live client (not self._api_key) so that
        # OAuth token refreshes applied via client.api_key are preserved.
        current_api_key = old_client.api_key
        self.client = create_openai_client(
            api_key=current_api_key,
            base_url=self._base_url,
            client_kwargs=self._client_kwargs,
        )
        self._api_key = current_api_key
        close_replaced_openai_client(old_client, client_kwargs=self._client_kwargs)
        return True

    @property
    def model_parameters(self) -> dict[str, Any]:
        """Parameters of the underlying model (for tracing / logging)."""
        model_parameters: dict[str, Any] = {"base_url": str(self.client.base_url)}
        model_parameters.update(self._generation_kwargs)
        return model_parameters

    async def aclose(self) -> None:
        """Close the underlying AsyncOpenAI HTTP client.

        Safe to call multiple times; subsequent calls are no-ops. Errors during
        close (including the harmless ``RuntimeError: Event loop is closed``
        that can occur on Windows/Python 3.14 during shutdown) are swallowed.
        """
        if self._client_instance is None:
            return
        try:
            await self._client_instance.close()
        except RuntimeError as exc:
            if "Event loop is closed" not in str(exc):
                raise
        except asyncio.CancelledError:
            return


def extract_reasoning_from_content(
    content: list[ContentPart],
) -> tuple[str, list[ContentPart]]:
    """Separate ThinkPart content from visible content parts.

    Returns a ``(reasoning_text, visible_parts)`` tuple where *reasoning_text*
    is the concatenated text of all ``ThinkPart`` items and *visible_parts*
    contains every non-``ThinkPart`` entry in its original order.
    """
    reasoning = ""
    visible: list[ContentPart] = []
    for part in content:
        if isinstance(part, ThinkPart):
            reasoning += part.think
        else:
            visible.append(part)
    return reasoning, visible


# -- reasoning debug stub ------------------------------------------------------
#
# Env-gated diagnostics for the "reasoning reached the provider but was never
# rendered" class of issues.  Set ``KIMIX_DEBUG_REASONING=1`` (or
# true/yes/on) to get stderr lines for:
#
# * every message/delta whose reasoning-ish fields were present but yielded
#   no extractable text (the drop detector in ``extract_reasoning_text``), and
# * every ``ThinkPart`` yielded by the streaming/non-streaming converters
#   (``OpenAICompatibleStreamedMessage``).
#
# The flag is read once and cached; tests may reset ``_REASONING_DEBUG_ENABLED``
# to re-read the environment.
_REASONING_DEBUG_ENABLED: bool | None = None


def reasoning_debug_enabled() -> bool:
    """Return whether reasoning debug logging is active (``KIMIX_DEBUG_REASONING``)."""
    global _REASONING_DEBUG_ENABLED
    if _REASONING_DEBUG_ENABLED is None:
        _REASONING_DEBUG_ENABLED = os.getenv("KIMIX_DEBUG_REASONING", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
    return _REASONING_DEBUG_ENABLED


def _reasoning_debug_log(message: str) -> None:
    """Emit one reasoning-debug line on stderr (bypasses the native print path)."""
    if reasoning_debug_enabled():
        print(f"[reasoning-debug] {message}", file=sys.stderr, flush=True)


def extract_reasoning_text(message_or_delta: object, reasoning_key: str | None) -> str | None:
    """Extract reasoning text from an OpenAI-compatible message/delta object.

    Backends disagree on which field carries reasoning content:

    * DeepSeek/Moonshot-style: ``reasoning_content`` (the configured key).
    * Command Code (``api.commandcode.ai``): ``reasoning`` (plain string) and
      ``reasoning_details`` (list of ``{"type": "reasoning.text", "text": ...}``
      blocks, Anthropic-style).  OpenRouter-style gateways may also emit
      ``{"type": "reasoning.summary", "summary": ...}`` blocks.

    The configured ``reasoning_key`` is tried first, then the ``reasoning`` /
    ``reasoning_details`` fallbacks, so providers that return reasoning under a
    different field still surface a ``ThinkPart`` (rendered as the ``[thinking]``
    block). Returns ``None`` when no field carries text, and also when
    ``reasoning_key`` is falsy (``""`` explicitly disables reasoning).

    Extraction prefers the first field that yields **non-empty** text: a field
    that is present but empty (e.g. ``reasoning_content: ""`` emitted by some
    gateways alongside a populated ``reasoning``) must not shadow populated
    fallbacks.  When every present field yields only empty text, the empty
    string is still returned so an explicitly empty reasoning block round-trips
    (Moonshot rejects thinking-mode histories whose assistant messages lost
    their reasoning field).
    """
    if not reasoning_key:
        return None

    def _text(value: object) -> str | None:
        if isinstance(value, str):
            return value
        if isinstance(value, list):
            parts: list[str] = []
            for block in value:
                text: object
                if isinstance(block, dict):
                    text = block.get("text")
                    if not isinstance(text, str):
                        # OpenRouter-style `reasoning.summary` blocks carry the
                        # text under `summary` instead of `text`.
                        text = block.get("summary")
                else:
                    text = getattr(block, "text", None)
                    if not isinstance(text, str):
                        text = getattr(block, "summary", None)
                # Never read `data`: `reasoning.encrypted` blocks carry an
                # encrypted signature, not displayable text.
                if isinstance(text, str):
                    parts.append(text)
            return "".join(parts) if parts else None
        return None

    empty_extraction: str | None = None
    present_fields: list[str] = []
    # Deduplicate while preserving priority order (a configured reasoning_key
    # equal to "reasoning"/"reasoning_details" must not be tried twice).
    for key in dict.fromkeys((reasoning_key, "reasoning", "reasoning_details")):
        value = getattr(message_or_delta, key, None)
        if value is None:
            continue
        present_fields.append(f"{key}({type(value).__name__})")
        text = _text(value)
        if text is None:
            continue
        if text:
            return text
        if empty_extraction is None:
            empty_extraction = text
    if empty_extraction is not None:
        return empty_extraction
    if present_fields:
        # Reasoning-ish fields were present but none yielded text (e.g. only
        # encrypted reasoning_details blocks, or an unrecognized field shape).
        # This is the "received by the provider but never rendered" drop point.
        _reasoning_debug_log(
            "reasoning fields present but no text extracted: " + ", ".join(present_fields)
        )
    return None


def is_effectively_empty_content_parts(content: Sequence[ContentPart]) -> bool:
    """Return True if *content* contains no visible text.

    A message whose visible content is empty or consists only of whitespace
    text parts is treated as having no visible content. This is used when
    deciding whether to omit the ``content`` field for assistant tool-call
    messages, which some backends reject when paired with an empty text part.
    """
    for part in content:
        if not isinstance(part, TextPart):
            return False
        if part.text.strip():
            return False
    return True


def _jsonable(value: Any) -> Any:
    """Convert a provider-specific extra field into plain JSON-serializable data."""
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def extract_tool_call_extras(tool_call: Any) -> dict[str, Any] | None:
    """Capture opaque provider fields that must be replayed with a tool call.

    Gemini 3 requires the ``thought_signature`` it attaches to every function
    call to be echoed back on the next request; without it the API rejects the
    whole history with ``Function call is missing a thought_signature``.  The
    OpenAI-compatible wire format carries the signature in
    ``tool_call.extra_content.google.thought_signature`` (see
    https://ai.google.dev/gemini-api/docs/thought-signatures), while some
    proxies flatten it to a top-level ``tool_call.thought_signature``.  Both
    shapes are normalized to the standard ``extra_content`` form so the
    provider can put them back verbatim.

    Returns ``None`` when the tool call carries no replayable extra data.
    """

    def _get(name: str) -> Any:
        if isinstance(tool_call, Mapping):
            return tool_call.get(name)
        return getattr(tool_call, name, None)

    extras: dict[str, Any] = {}
    extra_content = _jsonable(_get("extra_content"))
    # Only Gemini's ``google`` extension needs replaying here. Copying every
    # provider's opaque extra_content would change non-Gemini payloads without
    # any benefit, so leave other extensions untouched.
    if (
        isinstance(extra_content, dict)
        and isinstance(extra_content.get("google"), dict)
        and extra_content["google"]
    ):
        extras["extra_content"] = extra_content

    signature = _get("thought_signature")
    if isinstance(signature, str) and signature:
        normalized = extras.setdefault("extra_content", {})
        if isinstance(normalized.get("google"), dict):
            normalized["google"].setdefault("thought_signature", signature)
        else:
            normalized["google"] = {"thought_signature": signature}

    return extras or None


def apply_tool_call_extras(tool_call: dict[str, Any], extras: Mapping[str, Any] | None) -> None:
    """Write captured tool-call extras back into an OpenAI wire payload.

    ``extra_content`` is the documented OpenAI-compatible carrier for Gemini
    thought signatures and is echoed verbatim.  A top-level
    ``thought_signature`` entry (older captured data) is folded into
    ``extra_content.google`` instead of being sent as an unknown field.
    """
    if not extras:
        return

    extra_content = extras.get("extra_content")
    if isinstance(extra_content, Mapping) and extra_content:
        tool_call["extra_content"] = dict(extra_content)

    signature = extras.get("thought_signature")
    if isinstance(signature, str) and signature:
        normalized = tool_call.setdefault("extra_content", {})
        if isinstance(normalized, dict):
            google = normalized.get("google")
            if isinstance(google, dict):
                google.setdefault("thought_signature", signature)
            else:
                normalized["google"] = {"thought_signature": signature}


class BufferedChatCompletionToolCall(TypedDict, total=False):
    """Per-stream-index buffering state for streamed tool-call deltas."""

    id: str | None
    arguments: str
    emitted: bool
    extras: dict[str, Any]


def convert_chat_completion_stream_tool_call(
    tool_call: Any,
    buffered_by_index: dict[int, BufferedChatCompletionToolCall],
) -> list[StreamedMessagePart]:
    """Convert an OpenAI Chat Completions-style streamed tool-call delta into
    the normalized kosong stream-part protocol.

    OpenAI-compatible providers may emit argument chunks before the function
    name for a stream index. Buffer those early argument chunks until the
    first named header arrives, then emit the header with the buffered
    arguments prepended so no argument text is lost. After the header,
    subsequent argument chunks are emitted as ``ToolCallPart`` deltas.
    """
    function = tool_call.function
    if function is None:
        return []

    stream_index = getattr(tool_call, "index", None)
    name = function.name
    arguments = function.arguments
    has_name = isinstance(name, str) and len(name) > 0
    has_arguments = isinstance(arguments, str) and len(arguments) > 0
    extras = extract_tool_call_extras(tool_call)

    if stream_index is None:
        if has_name:
            return [
                ToolCall(
                    id=tool_call.id or str(uuid.uuid4()),
                    function=ToolCall.FunctionBody(name=name, arguments=arguments),
                    extras=extras,
                )
            ]
        if has_arguments:
            return [ToolCallPart(arguments_part=arguments)]
        return []

    buffered = buffered_by_index.get(stream_index)
    if buffered is None:
        buffered = BufferedChatCompletionToolCall(id=None, arguments="", emitted=False)
    if tool_call.id is not None:
        buffered["id"] = tool_call.id
    if extras:
        # The signature normally arrives in the same delta as the function name,
        # but buffer it anyway so a split first chunk still round-trips.
        buffered["extras"] = {**buffered.get("extras", {}), **extras}

    if not buffered["emitted"]:
        if not has_name:
            # Argument chunks arriving before the function name — buffer them
            # so they can be prepended to the header once the name arrives.
            if has_arguments:
                buffered["arguments"] = buffered["arguments"] + arguments
            buffered_by_index[stream_index] = buffered
            return []
        buffered["emitted"] = True
        initial_arguments: str | None
        if buffered["arguments"]:
            initial_arguments = buffered["arguments"] + (arguments or "")
        else:
            initial_arguments = arguments or None
        buffered["arguments"] = ""
        buffered_by_index[stream_index] = buffered
        return [
            ToolCall(
                id=buffered["id"] or tool_call.id or str(uuid.uuid4()),
                function=ToolCall.FunctionBody(name=name, arguments=initial_arguments),
                extras=buffered.get("extras"),
            )
        ]

    if not has_arguments:
        return []
    return [ToolCallPart(arguments_part=arguments)]


def extract_usage_from_chunk(chunk: ChatCompletionChunk) -> CompletionUsage | None:
    """Extract token usage from a streaming ``ChatCompletionChunk``.

    OpenAI-compatible APIs may place usage info at the top-level ``usage``
    field (standard) or nest it inside the first choice's model dump (some
    compatibility layers).  This helper handles both formats.
    """
    if chunk.usage:
        return chunk.usage
    if not chunk.choices:
        return None
    choice_dump: dict[str, object] = chunk.choices[0].model_dump()
    raw_usage = choice_dump.get("usage")
    if isinstance(raw_usage, CompletionUsage):
        return raw_usage
    if isinstance(raw_usage, dict):
        return CompletionUsage.model_validate(raw_usage)
    return None


def openai_cache_counts(
    total_input: int, details: Any, *, cached: int | None = None
) -> tuple[int, int]:
    """Cache reads and writes are disjoint subsets of the reported input."""
    if cached is None:
        cached = getattr(details, "cached_tokens", None)
    written = getattr(details, "cache_write_tokens", None)
    if type(cached) is not int or not 0 <= cached <= total_input:
        cached = 0
    if type(written) is not int or not 0 <= written <= total_input - cached:
        written = 0
    return cached, written


class OpenAICompatibleStreamedMessage(BaseStreamedMessage):
    """Base class for streamed messages using the OpenAI Chat Completions wire format.

    Handles both streaming and non-streaming responses, text / reasoning /
    tool-call delta processing, and usage extraction.  Subclasses only need
    to supply *reasoning_key* (e.g. ``"reasoning_content"`` for Kimi) and,
    optionally, override :meth:`_cached_tokens` for provider-specific cache-token
    extraction.
    """

    def __init__(
        self,
        response: ChatCompletion | AsyncStream[ChatCompletionChunk],
        *,
        reasoning_key: str | None = None,
    ):
        super().__init__()
        self._reasoning_key: str | None = reasoning_key
        if isinstance(response, ChatCompletion):
            self._watch = None
            self._iter = self._convert_non_stream_response(response)
        else:
            # Feed the stall watchdog with wire liveness: without this, a
            # backend that only emits SSE keep-alives while the model thinks
            # is killed as "stalled" even though the connection is healthy.
            self._watch = StallWatch()
            self._iter = self._convert_stream_response(response, watch=self._watch)
        self._usage: TokenUsage | None = None

    # -- usage (OpenAI-standard CompletionUsage → TokenUsage) ------------------

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage

    def _cached_tokens(self, usage: CompletionUsage) -> int | None:
        cached = getattr(usage.prompt_tokens_details, "cached_tokens", None)
        if cached is None:
            cached = getattr(usage, "cached_tokens", None)
        if cached is None:  # DeepSeek-compatible responses
            cached = getattr(usage, "prompt_cache_hit_tokens", None)
        return cached

    def _update_usage(self, usage: CompletionUsage) -> None:
        cached, written = openai_cache_counts(
            usage.prompt_tokens, usage.prompt_tokens_details, cached=self._cached_tokens(usage)
        )
        reasoning = getattr(usage.completion_tokens_details, "reasoning_tokens", None)
        if reasoning is None:
            reasoning = getattr(usage, "reasoning_tokens", None)
        # Frames are cumulative. A duplicate tail may omit a breakdown already
        # reported for this exact output count. Never add the snapshots.
        if (
            reasoning is None
            and self._usage is not None
            and self._usage.output == usage.completion_tokens
        ):
            reasoning = self._usage.reasoning_tokens
        self._usage = self._build_token_usage(
            input_other=usage.prompt_tokens - cached - written,
            output=usage.completion_tokens,
            input_cache_read=cached,
            input_cache_creation=written,
            reasoning_tokens=reasoning,
        )

    # -- non-streaming conversion ---------------------------------------------

    async def _convert_non_stream_response(
        self,
        response: ChatCompletion,
    ) -> AsyncIterator[StreamedMessagePart]:
        self._id = response.id
        if response.usage is not None:
            self._update_usage(response.usage)
        if not response.choices:
            # JSON-valid but schema-invalid body (the SDK constructs
            # leniently): nothing usable arrived, so treat it like a
            # garbled response.
            raise APIConnectionError(
                "Backend returned a chat completion without choices"
            )
        message = response.choices[0].message
        # Backends disagree on which field carries reasoning content (e.g.
        # ``reasoning_content`` for DeepSeek/Moonshot, ``reasoning`` for Command
        # Code), so fall back across the known fields.
        reasoning_content = extract_reasoning_text(message, self._reasoning_key)
        # Yield on presence, not truthiness: an explicitly empty
        # reasoning_content must round-trip as an empty ThinkPart so the
        # next request passes the field back (Moonshot rejects thinking-mode
        # histories whose assistant messages lost their reasoning field).
        if reasoning_content is not None:
            _reasoning_debug_log(
                f"non-stream response {response.id or '?'}: yielding ThinkPart "
                f"({len(reasoning_content)} chars)"
            )
            yield ThinkPart(think=reasoning_content)
        if message.content:
            yield TextPart(text=message.content)
        if message.tool_calls:
            for tool_call in message.tool_calls:
                if isinstance(tool_call, ChatCompletionMessageFunctionToolCall):
                    yield ToolCall(
                        id=tool_call.id or str(uuid.uuid4()),
                        function=ToolCall.FunctionBody(
                            name=tool_call.function.name,
                            arguments=tool_call.function.arguments,
                        ),
                        extras=extract_tool_call_extras(tool_call),
                    )

    # -- streaming conversion -------------------------------------------------

    async def _convert_stream_response(
        self,
        response: AsyncIterator[ChatCompletionChunk],
        *,
        watch: StallWatch | None = None,
    ) -> AsyncIterator[StreamedMessagePart]:
        buffered_tool_calls: dict[int, BufferedChatCompletionToolCall] = {}
        try:
            if isinstance(response, AsyncStream):
                # The openai SDK's AsyncStream aborts the whole response on the
                # first SSE event with an empty/invalid ``data:`` payload (some
                # backends emit such keep-alive events during long requests);
                # iterate through the tolerant wrapper instead.
                chunk_iter: AsyncIterator[ChatCompletionChunk] = _iter_tolerant_chunks(
                    response, watch=watch
                )
            else:
                chunk_iter = response
            async for chunk in chunk_iter:
                if watch is not None:
                    # Plain-iterator sources have no byte level to observe;
                    # each delivered chunk is the only progress signal.
                    watch.touch()
                if chunk.id:
                    self._id = chunk.id
                if usage := extract_usage_from_chunk(chunk):
                    self._update_usage(usage)

                if not chunk.choices:
                    continue

                delta = chunk.choices[0].delta

                # extract reasoning / thinking content
                reasoning_content = extract_reasoning_text(delta, self._reasoning_key)
                # Same presence-vs-truthiness rule as the non-stream path:
                # preserve an explicitly empty reasoning_content delta.
                if reasoning_content is not None:
                    _reasoning_debug_log(
                        f"stream chunk {chunk.id or '?'}: yielding ThinkPart "
                        f"({len(reasoning_content)} chars)"
                    )
                    yield ThinkPart(think=reasoning_content)

                # extract text content
                if delta.content:
                    yield TextPart(text=delta.content)

                # extract tool-call deltas
                for tool_call in delta.tool_calls or []:
                    for part in convert_chat_completion_stream_tool_call(
                        tool_call, buffered_tool_calls
                    ):
                        yield part
        except json.JSONDecodeError as e:
            # A glitching backend answered a 200 request with a body that is
            # not valid JSON; surface it as a retryable connection error
            # instead of a foreign json.JSONDecodeError that aborts the turn.
            raise convert_invalid_json_error(e) from e
        except (OpenAIError, httpx.HTTPError) as e:
            raise convert_error(e) from e
