"""FastAPI app, runtime and routes for the kimix middle-end."""

from __future__ import annotations

import hmac
import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import orjson
import regex as re
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette.datastructures import MutableHeaders

from . import __version__
from .analyze import (
    MiddleAnalyzer,
    extract_response_message,
    resolve_analyze_options,
)
from .config import MiddleConfig, MiddleSettings, ProviderConfig
from .errors import (
    ROTATE_KINDS,
    AttemptRecord,
    ClassifiedError,
    FailKind,
    TerminalError,
    map_terminal_error,
    openai_error_payload,
    redact,
)
from .ring import (
    ProviderRing,
    RingPick,
    Selection,
    UnknownModelError,
    extract_session_key,
)
from .state import StateStore
from .streaming import build_streaming_response
from .translate import (
    CapabilityMismatchError,
    history_has_reasoning_field,
    translate_non_stream_response,
    translate_request,
)
from .upstream import OpenedUpstream, UpstreamFailureInfo, UpstreamManager

logger = logging.getLogger("kimix.middle.server")

_LOCALHOST_HOSTNAMES = frozenset({"localhost", "127.0.0.1", "::1"})
_PROTECTED_PARAMS = frozenset({"model", "messages", "stream"})
_KIMI_LIKE_RE = re.compile(r"kimi|moonshot|deepseek|qwen|dashscope|minimax", re.IGNORECASE)
_OPENAI_LIKE_RE = re.compile(r"api\.openai\.com|azure|openai\.azure\.com", re.IGNORECASE)


def _extract_hostname(host_header: str) -> str:
    host_header = host_header.strip()
    if host_header.startswith("["):
        end = host_header.find("]")
        return host_header[1:end] if end != -1 else host_header
    return host_header.split(":", 1)[0]


def _is_localhost_host(host_header: str) -> bool:
    return _extract_hostname(host_header).lower() in _LOCALHOST_HOSTNAMES


def _is_localhost_origin(origin: str) -> bool:
    try:
        hostname = urlparse(origin).hostname
    except ValueError:
        return False
    return hostname is not None and hostname.lower() in _LOCALHOST_HOSTNAMES


class _MiddleSecurityMiddleware:
    """Pure ASGI middleware: Host/Origin guard, token auth, X-Kimix-Middle."""

    def __init__(
        self,
        app: Any,
        *,
        config_hash: str,
        token: str | None,
        enforce_localhost: bool,
    ) -> None:
        self.app = app
        self.config_hash = config_hash
        self.token = token
        self.enforce_localhost = enforce_localhost

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }

        async def send_with_header(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                mutable = MutableHeaders(scope=message)
                if "x-kimix-middle" not in mutable:
                    mutable.append("X-Kimix-Middle", self.config_hash[:8])
            await send(message)

        if self.enforce_localhost:
            host = headers.get("host", "")
            origin = headers.get("origin")
            if not _is_localhost_host(host) or (
                origin is not None and not _is_localhost_origin(origin)
            ):
                response = PlainTextResponse(
                    "Rejected: non-localhost Host or Origin header.",
                    status_code=403,
                )
                await response(scope, receive, send_with_header)
                return

        if self.token:
            authorization = headers.get("authorization", "")
            expected = f"Bearer {self.token}"
            if not hmac.compare_digest(
                authorization.encode("utf-8", errors="surrogateescape"),
                expected.encode("utf-8", errors="surrogateescape"),
            ):
                payload = openai_error_payload(
                    "Invalid or missing bearer token",
                    type_="authentication_error",
                    code="invalid_api_key",
                    param=None,
                )
                response = JSONResponse(status_code=401, content=payload)
                await response(scope, receive, send_with_header)
                return

        await self.app(scope, receive, send_with_header)


@dataclass
class RequestContext:
    requested_model: str
    body: dict[str, Any]
    headers: dict[str, str]
    stream: bool
    session_key: str | None
    selection: Selection
    tried: set[str] = field(default_factory=set)
    attempts: list[AttemptRecord] = field(default_factory=list)
    request_id_seed: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_monotonic: float = field(default_factory=time.monotonic)
    explicit_fallback_false: bool = False
    skipped_reason: str | None = None
    adaptive_retries: dict[str, int] = field(default_factory=dict)
    attempt_started: dict[str, float] = field(default_factory=dict)


class MiddleRuntime:
    def __init__(
        self,
        config: MiddleConfig,
        *,
        ring: ProviderRing,
        state_store: StateStore,
        upstream: UpstreamManager,
        actual_port: int,
        token: str | None = None,
        allow_remote: bool = False,
        state_path: Path | None = None,
        analyzer: MiddleAnalyzer | None = None,
    ) -> None:
        self.config = config
        self.settings: MiddleSettings = config.settings
        self.ring = ring
        self.state_store = state_store
        self.upstream = upstream
        self.actual_port = actual_port
        self.token = token
        self.allow_remote = allow_remote
        self.state_path = state_path or state_store.path
        self.analyzer: MiddleAnalyzer | None = analyzer
        self.warned: set[str] = set()
        self.warnings_log: list[str] = []

    # ── analyze mode hooks (failure-isolated) ────────────────────────────

    def analyze_begin(self, ctx: RequestContext) -> None:
        analyzer = self.analyzer
        if analyzer is None:
            return
        try:
            analyzer.on_request(
                request_id=ctx.request_id_seed,
                body=ctx.body,
                model=ctx.requested_model,
                stream=ctx.stream,
                session_key=ctx.session_key,
            )
        except Exception:
            logger.debug("middle analyze begin hook failed", exc_info=True)

    def analyze_chunk(self, ctx: RequestContext, chunk: dict[str, Any]) -> None:
        analyzer = self.analyzer
        if analyzer is None:
            return
        try:
            analyzer.on_chunk(request_id=ctx.request_id_seed, chunk=chunk)
        except Exception:
            logger.debug("middle analyze chunk hook failed", exc_info=True)

    def analyze_ok(
        self,
        ctx: RequestContext,
        *,
        message: dict[str, Any] | None,
        usage: Any,
        finish_reason: str | None,
        provider_alias: str | None,
        reasoning: str | None = None,
    ) -> None:
        analyzer = self.analyzer
        if analyzer is None:
            return
        try:
            analyzer.on_response(
                request_id=ctx.request_id_seed,
                message=message,
                usage=usage,
                finish_reason=finish_reason,
                provider=provider_alias,
                reasoning=reasoning,
                attempts=len(ctx.attempts),
            )
        except Exception:
            logger.debug("middle analyze response hook failed", exc_info=True)

    def analyze_error(
        self,
        ctx: RequestContext,
        *,
        error_kind: str | None = None,
        status: int | None = None,
        provider_alias: str | None = None,
    ) -> None:
        analyzer = self.analyzer
        if analyzer is None:
            return
        try:
            analyzer.on_error(
                request_id=ctx.request_id_seed,
                error_kind=error_kind,
                status=status,
                provider=provider_alias,
                attempts=len(ctx.attempts),
            )
        except Exception:
            logger.debug("middle analyze error hook failed", exc_info=True)

    # ── persistence ──────────────────────────────────────────────────────

    def snapshot_for_disk(self) -> dict[str, Any]:
        snap = self.ring.snapshot(self.config.config_hash)
        snap["saved_at"] = time.time()
        return snap

    def schedule_persist(self) -> None:
        self.state_store.request_flush(self.snapshot_for_disk)

    async def aclose(self) -> None:
        await self.state_store.flush_now(self.snapshot_for_disk)
        await self.upstream.aclose()
        analyzer = self.analyzer
        if analyzer is not None:
            try:
                analyzer.write()
            except Exception:
                logger.debug("middle analyze final write failed", exc_info=True)
            try:
                analyzer.close()
            except Exception:
                logger.debug("middle analyze stream log close failed", exc_info=True)

    # ── translation helpers ──────────────────────────────────────────────

    def resolve_reasoning_echo(self, provider: ProviderConfig, body: dict[str, Any]) -> str:
        if provider.reasoning_echo != "auto":
            return provider.reasoning_echo
        learned = self.ring.reasoning_echo.get(provider.alias)
        if learned in ("always", "never"):
            return learned
        candidate_text = f"{provider.model} {provider.url}"
        if _KIMI_LIKE_RE.search(candidate_text):
            return "always"
        if _OPENAI_LIKE_RE.search(candidate_text):
            return "never"
        return "always" if history_has_reasoning_field(body.get("messages")) else "never"

    def build_upstream_body(
        self, provider: ProviderConfig, body: dict[str, Any], stream: bool
    ) -> dict[str, Any]:
        reasoning_echo = self.resolve_reasoning_echo(provider, body)
        upstream_body, warnings = translate_request(
            body,
            provider,
            reasoning_echo_resolved=reasoning_echo,
            stream=stream,
            settings=self.settings,
            param_memo=self.ring.param_memo.get(provider.alias),
            warned=self.warned,
        )
        for warning in warnings:
            self.warnings_log.append(warning)
            logger.warning("middle: %s", warning)
        return upstream_body

    # ── attempt / error helpers ──────────────────────────────────────────

    def record_attempt(
        self,
        ctx: RequestContext,
        provider: ProviderConfig,
        classified: ClassifiedError,
        *,
        rotated: bool,
        emitted: bool,
        ms: int | None = None,
        adaptive_retries: int = 0,
    ) -> AttemptRecord:
        if ms is None:
            started = ctx.attempt_started.get(provider.alias)
            if started is not None:
                ms = int((time.monotonic() - started) * 1000)
            else:
                ms = int((time.monotonic() - ctx.started_monotonic) * 1000)
        record = AttemptRecord.from_classified(
            provider=provider.alias,
            key=provider.api_key,
            classified=classified,
            ms=ms,
            rotated=rotated,
            emitted=emitted,
            adaptive_retries=adaptive_retries,
        )
        ctx.attempts.append(record)
        return record

    def record_stream_attempt(
        self,
        ctx: RequestContext,
        provider: ProviderConfig,
        classified: ClassifiedError,
        *,
        rotated: bool,
        emitted: bool,
    ) -> AttemptRecord:
        return self.record_attempt(
            ctx, provider, classified, rotated=rotated, emitted=emitted
        )

    def _ring_snapshot(self) -> dict[str, Any]:
        return {
            "cursor": self.ring.cursor,
            "cooldown": dict(self.ring.cooldown),
        }

    def terminal_error(self, ctx: RequestContext) -> TerminalError:
        available = ["auto", *self.config.aliases]
        return map_terminal_error(
            ctx.attempts,
            configured_alias_count=len(self.config.providers),
            explicit_fallback_false=ctx.explicit_fallback_false,
            settings=self.settings,
            ring_snapshot=self._ring_snapshot(),
            available=available,
            cooldown_map=self.ring.cooldown,
            now=self.ring.now_fn(),
            skipped_reason=ctx.skipped_reason,
            error_detail=self.settings.error_detail,
        )

    def error_response(self, terminal: TerminalError, ctx: RequestContext | None = None) -> JSONResponse:
        headers = dict(terminal.headers)
        if ctx is not None and ctx.attempts:
            headers["middle-provider"] = ctx.attempts[-1].provider
        return JSONResponse(
            status_code=terminal.status,
            content=terminal.payload,
            headers=headers,
        )

    def stream_error_payload(
        self,
        ctx: RequestContext,
        *,
        failed_provider: ProviderConfig,
        classified: ClassifiedError,
        emitted: bool,
    ) -> dict[str, Any]:
        terminal = self.terminal_error(ctx)
        return terminal.payload

    async def hot_switch_stream(
        self,
        ctx: RequestContext,
        failed_provider: ProviderConfig,
        classified: ClassifiedError,
        *,
        emitted: bool,
    ) -> tuple[OpenedUpstream, ProviderConfig] | None:
        # Record the failed provider attempt up-front so terminal error payloads
        # always include it.  Whether a switch actually happens depends on the
        # error kind and the explicit-pin fallback policy.
        record = self.record_stream_attempt(
            ctx, failed_provider, classified, rotated=False, emitted=emitted
        )
        eligible = (
            classified.kind in ROTATE_KINDS
            and classified.kind.value in self.settings.auto_rotate_on
            and not ctx.explicit_fallback_false
        )
        if not eligible:
            return None
        stub_pick = RingPick(
            provider=failed_provider,
            ring_index=self.ring.first_index(failed_provider.alias),
        )
        self.ring.on_failure(
            ctx.selection,
            stub_pick,
            classified,
            retry_after_s=classified.retry_after_s,
        )
        self.schedule_persist()
        record.rotated = True
        while True:
            pick = self.ring.next_candidate(ctx.selection, ctx.tried)
            if pick is None:
                return None
            provider = pick.provider
            ctx.tried.add(provider.alias)
            ctx.attempt_started[provider.alias] = time.monotonic()
            try:
                upstream_body = self.build_upstream_body(provider, ctx.body, stream=True)
                break
            except CapabilityMismatchError as exc:
                # Local capability mismatch: no upstream call was made, so do
                # not cool the provider down; try the next capable candidate.
                cap_error = ClassifiedError(
                    kind=FailKind.DETERMINISTIC,
                    status=400,
                    code="capability_mismatch",
                    type="invalid_request_error",
                    message=str(exc),
                    excerpt=str(exc),
                )
                self.record_stream_attempt(
                    ctx, provider, cap_error, rotated=True, emitted=emitted
                )
        opened = await self.upstream.open_chat(
            provider,
            upstream_body,
            stream=True,
            first_byte_timeout_s=self.settings.first_byte_timeout_s,
        )
        if isinstance(opened, UpstreamFailureInfo):
            failure = opened.classified
            if (
                failure.kind in ROTATE_KINDS
                and failure.kind.value in self.settings.auto_rotate_on
            ):
                self.ring.on_failure(
                    ctx.selection,
                    pick,
                    failure,
                    retry_after_s=failure.retry_after_s,
                )
                self.schedule_persist()
            self.record_stream_attempt(
                ctx, provider, failure, rotated=False, emitted=emitted
            )
            return None
        self.ring.on_success(ctx.selection, pick, ctx.session_key)
        self.schedule_persist()
        return opened, provider

    # ── views ────────────────────────────────────────────────────────────

    def state_view(self) -> dict[str, Any]:
        view = self.ring.state_view(self.ring.now_fn())
        disk_saved = self.state_store.read_disk_saved_at()
        view.update(
            {
                "schema": 1,
                "version": __version__,
                "config_hash": self.config.config_hash,
                "persist_state": self.settings.persist_state,
                "state_path": str(self.state_path),
                "last_saved_at": self.state_store.last_saved_at,
                "disk_saved_at": disk_saved,
            }
        )
        return view

    def health_payload(self) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "config_hash": self.config.config_hash,
            "providers": self.ring.cooldown_summary(self.ring.now_fn()),
        }


def _error_response(
    runtime: MiddleRuntime,
    status: int,
    *,
    message: str,
    type_: str,
    code: str,
    param: str | None = None,
    middle: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    payload = openai_error_payload(
        message,
        type_=type_,
        code=code,
        param=param,
        middle=middle if runtime.settings.error_detail else None,
        error_detail=runtime.settings.error_detail,
    )
    return JSONResponse(status_code=status, content=payload, headers=headers or {})


async def _read_json_body(
    request: Request, runtime: MiddleRuntime
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    limit = runtime.settings.max_request_bytes
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > limit:
                return None, _error_response(
                    runtime,
                    413,
                    message=f"Request body exceeds max_request_bytes ({limit})",
                    type_="invalid_request_error",
                    code="request_too_large",
                )
        except ValueError:
            pass
    raw = await request.body()
    if len(raw) > limit:
        return None, _error_response(
            runtime,
            413,
            message=f"Request body exceeds max_request_bytes ({limit})",
            type_="invalid_request_error",
            code="request_too_large",
        )
    try:
        data = orjson.loads(raw)
    except Exception:
        return None, _error_response(
            runtime,
            400,
            message="Request body must be valid JSON",
            type_="invalid_request_error",
            code="invalid_request_error",
        )
    if not isinstance(data, dict):
        return None, _error_response(
            runtime,
            400,
            message="Request body must be a JSON object",
            type_="invalid_request_error",
            code="invalid_request_error",
        )
    return data, None


def create_app(
    config: MiddleConfig,
    *,
    runtime: MiddleRuntime | None = None,
    transport: Any = None,
    actual_port: int | None = None,
    token: str | None = None,
    allow_remote: bool = False,
    state_path: str | Path | None = None,
    host: str = "127.0.0.1",
    analyze: bool | None = None,
    analyze_output: str | Path | None = None,
    analyze_format: str | None = None,
    stream_log_dir: str | Path | None = None,
    stream_log: bool | None = None,
) -> FastAPI:
    analyze_enabled, analyze_path, analyze_fmt = resolve_analyze_options(
        config.settings, analyze, analyze_output, analyze_format
    )
    sl_dir: Path | None = None
    effective_stream_log = stream_log if stream_log is not None else getattr(config.settings, "stream_log", True)
    if analyze_enabled and effective_stream_log:
        raw_sl = stream_log_dir if stream_log_dir is not None else (getattr(config.settings, "stream_log_dir", "") or None)
        if raw_sl:
            sl_dir = Path(raw_sl)
            if not sl_dir.is_absolute():
                base = analyze_path.parent if analyze_path is not None else Path.cwd()
                sl_dir = base / sl_dir
        else:
            base = analyze_path.parent if analyze_path is not None else Path.cwd()
            sl_dir = base / "streams"
    analyzer: MiddleAnalyzer | None = None
    if analyze_enabled:
        analyzer = MiddleAnalyzer(
            output_path=analyze_path,
            format=analyze_fmt,
            max_requests=config.settings.analyze_max_requests,
            config_hash=config.config_hash,
            stream_log_dir=sl_dir,
        )
    if runtime is None:
        if state_path is not None:
            resolved_state_path = Path(state_path)
        else:
            candidate = Path(config.settings.state_path)
            resolved_state_path = candidate if candidate.is_absolute() else Path.cwd() / candidate
        state_store = StateStore(
            resolved_state_path,
            config.config_hash,
            enabled=config.settings.persist_state,
            flush_ms=config.settings.state_flush_ms,
        )
        loaded = state_store.load()
        ring = ProviderRing(config)
        ring.restore(loaded, config.config_hash)
        upstream = UpstreamManager(config, transport=transport)
        runtime = MiddleRuntime(
            config,
            ring=ring,
            state_store=state_store,
            upstream=upstream,
            actual_port=actual_port if actual_port is not None else config.settings.port,
            token=token or None,
            allow_remote=allow_remote,
            state_path=resolved_state_path,
            analyzer=analyzer,
        )
    else:
        if actual_port is not None:
            runtime.actual_port = actual_port
        if token is not None:
            runtime.token = token or None
        runtime.allow_remote = allow_remote
        if analyzer is not None:
            runtime.analyzer = analyzer

    host_is_loopback = host.strip().lower().strip("[]") in _LOCALHOST_HOSTNAMES
    enforce_localhost = host_is_loopback and not runtime.allow_remote

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await runtime.aclose()

    app = FastAPI(
        title="kimix middle",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.middle_runtime = runtime
    app.add_middleware(
        _MiddleSecurityMiddleware,
        config_hash=config.config_hash,
        token=runtime.token,
        enforce_localhost=enforce_localhost,
    )

    @app.get("/v1/models")
    @app.get("/models")
    async def list_models() -> JSONResponse:
        return JSONResponse(content=config.models_payload())

    @app.get("/health")
    @app.get("/middle/health")
    async def health() -> JSONResponse:
        return JSONResponse(content=runtime.health_payload())

    @app.get("/middle/version")
    async def middle_version() -> JSONResponse:
        return JSONResponse(
            content={
                "version": __version__,
                "port": runtime.actual_port,
                "config_hash": config.config_hash,
                "aliases": config.aliases,
                "ring": list(config.ring_order),
                "default_stream": True,
            }
        )

    @app.get("/middle/state")
    async def middle_state() -> JSONResponse:
        return JSONResponse(content=runtime.state_view())

    @app.get("/middle/analyze")
    async def middle_analyze(request: Request) -> Any:
        analyzer = runtime.analyzer
        if analyzer is None:
            return JSONResponse(content={"enabled": False})
        report = analyzer.report()
        fmt = (request.query_params.get("format") or "json").strip().lower()
        if fmt in ("md", "markdown"):
            return PlainTextResponse(
                analyzer.render_markdown(report), media_type="text/markdown"
            )
        return JSONResponse(content=report)

    @app.delete("/middle/analyze")
    async def middle_analyze_delete() -> JSONResponse:
        analyzer = runtime.analyzer
        if analyzer is None:
            return JSONResponse(content={"ok": True, "enabled": False, "cleared": False})
        analyzer.reset()
        analyzer.write()
        return JSONResponse(content={"ok": True, "enabled": True, "cleared": True})

    @app.get("/middle/providers")
    async def middle_providers() -> JSONResponse:
        return JSONResponse(content=runtime.ring.providers_view(runtime.ring.now_fn()))

    @app.post("/middle/rotate")
    async def middle_rotate(request: Request) -> JSONResponse:
        body, error = await _read_json_body(request, runtime)
        if error is not None:
            return error
        assert body is not None
        to_alias = body.get("to")
        advance = body.get("advance")
        if (to_alias is None) == (advance is None):
            return _error_response(
                runtime,
                400,
                message="provide either 'to' or 'advance'",
                type_="invalid_request_error",
                code="invalid_request_error",
            )
        if to_alias is not None:
            if not isinstance(to_alias, str) or to_alias not in config.providers:
                return _error_response(
                    runtime,
                    400,
                    message=f"unknown provider alias '{to_alias}'",
                    type_="invalid_request_error",
                    code="invalid_request_error",
                    param="to",
                )
            runtime.ring.rotate(to_alias=to_alias)
        else:
            if isinstance(advance, bool) or not isinstance(advance, int):
                return _error_response(
                    runtime,
                    400,
                    message="'advance' must be an integer",
                    type_="invalid_request_error",
                    code="invalid_request_error",
                    param="advance",
                )
            runtime.ring.rotate(advance=advance)
        runtime.schedule_persist()
        return JSONResponse(
            content={
                "ok": True,
                "cursor": runtime.ring.cursor_view(),
                "state": runtime.state_view(),
            }
        )

    @app.delete("/middle/state")
    async def middle_delete_state() -> JSONResponse:
        await runtime.state_store.cancel_pending()
        runtime.state_store.delete_file()
        runtime.ring.clear_runtime_state()
        runtime.state_store.last_saved_at = None
        runtime.state_store.disk_saved_at = None
        return JSONResponse(content={"ok": True, "cleared": True})

    @app.post("/v1/completions")
    async def legacy_completions() -> JSONResponse:
        return _error_response(
            runtime,
            501,
            message=(
                "Legacy /v1/completions is not supported by kimix middle; "
                "use /v1/chat/completions"
            ),
            type_="not_implemented",
            code="not_implemented",
        )

    async def _not_supported(path: str) -> JSONResponse:
        return _error_response(
            runtime,
            404,
            message=f"{path} is not supported by kimix middle",
            type_="not_found_error",
            code="not_supported",
        )

    @app.post("/v1/responses")
    async def not_supported_responses(request: Request) -> JSONResponse:
        return await _not_supported(request.url.path)

    @app.post("/v1/messages")
    async def not_supported_messages(request: Request) -> JSONResponse:
        return await _not_supported(request.url.path)

    @app.post("/v1/embeddings")
    async def not_supported_embeddings(request: Request) -> JSONResponse:
        return await _not_supported(request.url.path)

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    async def chat_completions(request: Request) -> Any:
        return await _handle_chat(runtime, request)

    @app.api_route(
        "/v1/{rest:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    )
    async def v1_catch_all(request: Request, rest: str) -> JSONResponse:
        return await _not_supported(request.url.path)

    return app


async def _handle_chat(runtime: MiddleRuntime, request: Request) -> Any:
    config = runtime.config
    settings = runtime.settings
    ring = runtime.ring

    body, error = await _read_json_body(request, runtime)
    if error is not None:
        return error
    assert body is not None

    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return _error_response(
            runtime,
            400,
            message="model is required and must be a non-empty string",
            type_="invalid_request_error",
            code="invalid_request_error",
            param="model",
        )
    model = model.strip()

    available = ["auto", *config.aliases]
    if model != "auto" and model not in config.providers:
        middle = None
        if settings.error_detail:
            middle = {
                "attempts": [],
                "ring": runtime._ring_snapshot(),
                "available": available,
            }
        return _error_response(
            runtime,
            404,
            message=f"Model '{model}' is not available; available: {', '.join(available)}",
            type_="invalid_request_error",
            code="model_not_found",
            param="model",
            middle=middle,
        )

    messages = body.get("messages")
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        return _error_response(
            runtime,
            400,
            message="messages must be a list of objects",
            type_="invalid_request_error",
            code="invalid_request_error",
            param="messages",
        )

    if "stream" in body and body.get("stream") is not None:
        stream = bool(body.get("stream"))
    else:
        stream = True

    headers = {k.lower(): v for k, v in request.headers.items()}
    try:
        session_key = extract_session_key(body, headers)
        selection = ring.begin_selection(model, session_key)
    except UnknownModelError:
        return _error_response(
            runtime,
            404,
            message=f"Model '{model}' is not available",
            type_="invalid_request_error",
            code="model_not_found",
            param="model",
        )

    ctx = RequestContext(
        requested_model=model,
        body=body,
        headers=headers,
        stream=stream,
        session_key=session_key,
        selection=selection,
    )
    explicit_fallback_false = (
        selection.mode == "explicit"
        and not ring.providers[selection.explicit_alias or ""].fallback
    )
    ctx.explicit_fallback_false = explicit_fallback_false
    if explicit_fallback_false and len(config.providers) > 1:
        ctx.skipped_reason = "fallback=false"
    runtime.analyze_begin(ctx)

    max_attempts = settings.max_attempts or max(1, len(config.providers) * 2)

    while len(ctx.tried) < max_attempts:
        pick = ring.next_candidate(selection, ctx.tried)
        if pick is None:
            break
        provider = pick.provider
        ctx.tried.add(provider.alias)
        ctx.attempt_started[provider.alias] = time.monotonic()

        adaptive_count = 0
        echo_retried = False
        outcome: tuple[Any, ...] | None = None

        while True:  # per-provider adaptive retry loop
            try:
                upstream_body = runtime.build_upstream_body(provider, body, stream)
            except CapabilityMismatchError as exc:
                classified = ClassifiedError(
                    kind=FailKind.DETERMINISTIC,
                    status=400,
                    code="capability_mismatch",
                    type="invalid_request_error",
                    message=str(exc),
                    excerpt=str(exc),
                )
                # A provider that lacks a required input modality (image/video/
                # audio) never receives an upstream call and is not cooled down.
                # In auto mode (or explicit fallback=true), route to the next
                # capable provider instead of failing the whole request.
                can_fallback = not ctx.explicit_fallback_false
                runtime.record_attempt(
                    ctx,
                    provider,
                    classified,
                    rotated=can_fallback,
                    emitted=False,
                    ms=0,
                )
                if not can_fallback:
                    terminal = runtime.terminal_error(ctx)
                    return _analyze_terminal(runtime, ctx, terminal)
                outcome = None
                break

            opened = await runtime.upstream.open_chat(
                provider,
                upstream_body,
                stream=stream,
                first_byte_timeout_s=settings.first_byte_timeout_s,
            )

            if isinstance(opened, UpstreamFailureInfo):
                classified = opened.classified
                if (
                    classified.kind == FailKind.DETERMINISTIC
                    and classified.status in (400, 422)
                ):
                    if (
                        classified.reasoning_echo_hint
                        and provider.reasoning_echo == "auto"
                        and not echo_retried
                    ):
                        ring.reasoning_echo[provider.alias] = classified.reasoning_echo_hint
                        runtime.schedule_persist()
                        echo_retried = True
                        adaptive_count += 1
                        ctx.adaptive_retries[provider.alias] = adaptive_count
                        continue
                    param = classified.unsupported_param
                    if param and param not in _PROTECTED_PARAMS:
                        if param in upstream_body and adaptive_count < 3:
                            ring.param_memo.setdefault(provider.alias, set()).add(param)
                            runtime.schedule_persist()
                            adaptive_count += 1
                            ctx.adaptive_retries[provider.alias] = adaptive_count
                            continue
                        logger.warning(
                            "provider '%s' rejected unsupported parameter '%s' (cannot adapt): %s",
                            provider.alias,
                            param,
                            classified.excerpt,
                        )
                outcome = ("failure", classified, opened.status, opened.elapsed_ms)
                break

            # 2xx opened
            if stream:
                outcome = ("stream", opened)
                break

            try:
                payload = orjson.loads(opened.body_bytes or b"")
                if not isinstance(payload, dict):
                    raise ValueError("response body is not a JSON object")
            except Exception as exc:
                await runtime.upstream.close_opened(opened)
                classified = ClassifiedError(
                    kind=FailKind.ROTATE_NETWORK,
                    status=opened.response.status_code if opened.response is not None else 200,
                    message="upstream returned invalid JSON",
                    excerpt=redact(str(exc)),
                )
                outcome = ("failure", classified, classified.status, opened.elapsed_ms)
                break

            choices = payload.get("choices")
            if (
                not isinstance(choices, list)
                or not choices
                or any(not isinstance(choice, dict) for choice in choices)
            ):
                await runtime.upstream.close_opened(opened)
                classified = ClassifiedError(
                    kind=FailKind.ROTATE_SERVER,
                    status=opened.response.status_code if opened.response is not None else 200,
                    message="upstream returned a chat completion without choices",
                )
                outcome = ("failure", classified, classified.status, opened.elapsed_ms)
                break

            outcome = ("json", opened, payload)
            break

        if outcome is None:
            # Skipped locally due to capability mismatch; try next candidate.
            continue

        tag = outcome[0]

        if tag in ("stream", "json"):
            opened = outcome[1]
            ring.on_success(selection, pick, session_key)
            runtime.schedule_persist()
            if tag == "stream":
                return build_streaming_response(runtime, ctx, opened, provider)
            payload = outcome[2]
            await runtime.upstream.close_opened(opened)
            translated = translate_non_stream_response(
                payload,
                provider=provider,
                requested_model=model,
                request_id_seed=ctx.request_id_seed,
                config_hash=config.config_hash[:8],
            )
            response_message, response_finish = extract_response_message(translated)
            runtime.analyze_ok(
                ctx,
                message=response_message,
                usage=translated.get("usage"),
                finish_reason=response_finish,
                provider_alias=provider.alias,
            )
            return JSONResponse(
                content=translated,
                headers={
                    "middle-provider": provider.alias,
                    "middle-upstream-model": provider.model,
                },
            )

        classified = outcome[1]
        ms = outcome[3]
        rotatable = (
            classified.kind in ROTATE_KINDS
            and classified.kind.value in settings.auto_rotate_on
            and not ctx.explicit_fallback_false
        )

        if not rotatable:
            runtime.record_attempt(
                ctx,
                provider,
                classified,
                rotated=False,
                emitted=False,
                ms=ms,
                adaptive_retries=adaptive_count,
            )
            terminal = runtime.terminal_error(ctx)
            return _analyze_terminal(runtime, ctx, terminal)

        runtime.record_attempt(
            ctx,
            provider,
            classified,
            rotated=True,
            emitted=False,
            ms=ms,
            adaptive_retries=adaptive_count,
        )
        ring.on_failure(
            selection, pick, classified, retry_after_s=classified.retry_after_s
        )
        runtime.schedule_persist()

    terminal = runtime.terminal_error(ctx)
    return _analyze_terminal(runtime, ctx, terminal)


def _analyze_terminal(runtime: MiddleRuntime, ctx: RequestContext, terminal: TerminalError) -> JSONResponse:
    error_code: str | None = None
    payload = terminal.payload if isinstance(terminal.payload, dict) else None
    if payload is not None:
        error_block = payload.get("error")
        if isinstance(error_block, dict):
            code = error_block.get("code")
            if isinstance(code, str):
                error_code = code
    provider_alias = ctx.attempts[-1].provider if ctx.attempts else None
    runtime.analyze_error(
        ctx,
        error_kind=error_code,
        status=terminal.status,
        provider_alias=provider_alias,
    )
    return runtime.error_response(terminal, ctx)
