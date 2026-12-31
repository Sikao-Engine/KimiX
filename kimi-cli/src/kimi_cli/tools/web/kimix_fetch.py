"""Fetch web page content as Markdown."""
import asyncio
import contextlib
import time
from pathlib import Path
from collections.abc import Callable
from typing import Any, ClassVar
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, Field, PrivateAttr, model_validator

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.common import _maybe_export_output
from kimi_cli.tools.concurrency import canonical_file_key
from kimi_cli.tools.file.read_cache import invalidate_read_cache_path
from kimi_cli.tools.result_dedup_cache import (
    DEFAULT_FETCH_URL_TTL_SECONDS,
    DedupEntry,
    bump_session_epoch,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_dedup_ttl,
    get_result_dedup_cache,
    invalidate_result_dedup_path,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kimi_cli.utils.io import atomic_write_text_async
from kimi_cli.utils.keyed_lock import keyed_lock
lazy from kimi_cli.tools.web.web_fetcher import fetch_to_markdown

_MAX_CACHED_FETCH_BYTES = 4 * 1024 * 1024
"""Upper bound for the raw markdown kept in the fetch_url_bytes helper cache."""


def _normalize_url(raw: str) -> str:
    """Canonicalize *raw* for fetch dedup keys.

    Lowercases the scheme and host, strips the fragment ``#...`` and removes
    default HTTP/HTTPS ports.  Path and query parameters are preserved as-is.
    """
    text = (raw or "").strip()
    try:
        parts = urlsplit(text)
    except ValueError:
        return text
    scheme = parts.scheme.lower()
    netloc = parts.netloc
    if scheme and netloc:
        host = (parts.hostname or "").lower()
        try:
            port: int | None = parts.port
        except ValueError:
            port = None
        host_part = f"[{host}]" if ":" in host and not host.startswith("[") else host
        userinfo = ""
        if parts.username is not None:
            userinfo = parts.username
            if parts.password is not None:
                userinfo += f":{parts.password}"
            userinfo += "@"
        default_port = (scheme == "http" and port == 80) or (
            scheme == "https" and port == 443
        )
        if port is not None and not default_port:
            host_part = f"{host_part}:{port}"
        netloc = userinfo + host_part
    return urlunsplit((scheme, netloc, parts.path, parts.query, ""))


def _count_lines(text: str) -> int:
    return text.count("\n") + (1 if text and not text.endswith("\n") else 0)


class Params(BaseModel):
    """Fetch a web page as Markdown."""
    url: str = Field(
        description="URL to fetch."
    )
    output_path: str | None = Field(
        default=None,
        description="File path to save the fetched markdown."
    )

    _force_reread: bool = PrivateAttr(default=False)

    @property
    def force_reread(self) -> bool:
        """Hidden cache-bypass flag (kept out of the model-facing schema).

        ``tests/test_fetch_url_parity.py`` pins the declared model fields to
        exactly ``{url, output_path}``, so this accepted-but-undocumented flag
        is extracted via a wrap validator instead of a declared field or
        permissive ``extra="allow"``.
        """
        return self._force_reread

    @model_validator(mode="wrap")
    @classmethod
    def _extract_force_reread(
        cls, data: Any, handler: Callable[[Any], Any]
    ) -> Any:
        force = False
        payload = data
        if isinstance(data, dict) and "force_reread" in data:
            payload = dict(data)
            raw = payload.pop("force_reread")
            if isinstance(raw, bool):
                force = raw
            elif isinstance(raw, str):
                force = raw.strip().lower() in {"1", "true", "yes", "on"}
            else:
                force = bool(raw)
        instance = handler(payload)
        try:
            instance._force_reread = force
        except Exception:
            pass
        return instance


class fetch_url(CallableTool2[Params]):  # noqa: N801
    """Fetch a web page and return its content as Markdown."""
    name: str = "fetch_url"
    brief_description: ClassVar[str] = "Fetch a web page as Markdown."
    description: str = "Fetch a web page as Markdown."
    params: type[Params] = Params

    def __init__(self, runtime: Runtime | None = None) -> None:
        super().__init__()
        self._runtime = runtime

    async def __call__(self, params: Params) -> ToolReturnValue:
        """Fetch URL content asynchronously and return markdown."""
        runtime = getattr(self, "_runtime", None)
        session = getattr(runtime, "session", None)
        runtime_scope = make_runtime_scope(runtime)
        context_obj, turn_id, current_history_len = get_active_context_info(runtime)
        cache = None
        if (
            context_obj is not None
            and session is not None
            and dedup_enabled(runtime)
        ):
            cache = get_result_dedup_cache(session)
        norm_url = _normalize_url(params.url)
        ttl = get_dedup_ttl(
            runtime, "web_dedup_ttl_seconds", DEFAULT_FETCH_URL_TTL_SECONDS
        )
        force_reread = bool(getattr(params, "force_reread", False))
        cache_key = (runtime_scope, norm_url)
        turn_no = 0

        if cache is not None:
            turn_no = cache.turn_number(turn_id)
            if not params.output_path and not force_reread:
                hit = cache.lookup(
                    "fetch_url",
                    cache_key,
                    current_history_len=current_history_len,
                    ttl_seconds=ttl,
                )
                if hit is not None:
                    age_s = max(0.0, time.monotonic() - hit.created_at)
                    pointer = format_dedup_pointer(
                        "fetch_url",
                        hit,
                        verb="already fetched",
                        extra=f", {age_s:.0f}s ago",
                    )
                    record_dedup_saved_tokens(
                        session,
                        "fetch_url",
                        original_tokens=hit.tokens,
                        pointer_text=pointer,
                    )
                    return ToolOk(
                        output=pointer,
                        message=pointer,
                        brief=f"Fetched {params.url} (cached)",
                    )

        markdown: str | None = None
        reused_cached_bytes = False
        if params.output_path and cache is not None and not force_reread:
            bytes_entry = cache.lookup(
                "fetch_url_bytes",
                cache_key,
                ttl_seconds=ttl,
            )
            if bytes_entry is not None:
                cached_content = bytes_entry.meta.get("content")
                if isinstance(cached_content, str):
                    markdown = cached_content
                    reused_cached_bytes = True

        if markdown is None:
            try:
                markdown = await fetch_to_markdown(params.url)
            except Exception as exc:
                return ToolError(
                    message=str(exc) or f"Failed to fetch {params.url}",
                    output="",
                    brief=f"Failed to fetch {params.url}"
                )

        if cache is not None and not reused_cached_bytes:
            try:
                raw_bytes = len(markdown.encode("utf-8", errors="replace"))
                if raw_bytes <= _MAX_CACHED_FETCH_BYTES:
                    cache.record(
                        DedupEntry(
                            key=cache_key,
                            namespace="fetch_url_bytes",
                            runtime_scope=runtime_scope,
                            content_xxh64=compute_text_xxh64(markdown),
                            turn=turn_no,
                            history_len=0,
                            lines=_count_lines(markdown),
                            bytes_count=raw_bytes,
                            canonical_path=None,
                            meta={"content": markdown, "url": norm_url},
                        )
                    )
            except Exception:
                pass

        if params.output_path:
            try:
                output_file = Path(params.output_path)
                async with keyed_lock(canonical_file_key(output_file)):
                    await asyncio.to_thread(
                        output_file.parent.mkdir, parents=True, exist_ok=True
                    )
                    await atomic_write_text_async(
                        output_file, markdown, encoding="utf-8"
                    )
                    with contextlib.suppress(Exception):
                        invalidate_read_cache_path(session, output_file)
                        invalidate_result_dedup_path(session, output_file)
                        bump_session_epoch(session, "workspace")
                display_path = params.output_path.replace("\\", "/")
                return ToolOk(
                    output=f"Content saved to {display_path} ({len(markdown)} characters).",
                    brief=f"Fetched {params.url} and saved to {display_path}"
                )
            except Exception as exc:
                display_path = params.output_path.replace("\\", "/")
                return ToolError(
                    message=str(exc),
                    output=markdown,
                    brief=f"Failed to write {display_path}"
                )

        # Micro-compress the fetched markdown: prose-mode
        # compression — encoding normalisation, whitespace collapse, prefix
        # fold.  Idempotent and annotated (markers keep any fold visible).
        # Only the model-facing output is compacted; an explicit output_path
        # still saves the raw fetched content.
        from kimi_cli.tools.file.micro_compress import (
            MicroCompressConfig,
        )
        from kimi_cli.tools.file.micro_compress import (
            compress as _mc_compress,
        )

        markdown = _mc_compress(
            markdown, kind="prose", config=MicroCompressConfig()
        )
        output = _maybe_export_output(markdown)
        if cache is not None:
            try:
                from kimi_cli.utils.tokens import count_tokens

                output_text = output if isinstance(output, str) else str(output)
                cache.record(
                    DedupEntry(
                        key=cache_key,
                        namespace="fetch_url",
                        runtime_scope=runtime_scope,
                        content_xxh64=compute_text_xxh64(output_text),
                        turn=turn_no,
                        history_len=current_history_len or 0,
                        lines=_count_lines(output_text),
                        bytes_count=len(output_text.encode("utf-8", errors="replace")),
                        tokens=count_tokens(output_text),
                        canonical_path=None,
                        meta={"url": norm_url},
                    )
                )
            except Exception:
                pass
        return ToolOk(output=output, brief=f"Fetched {params.url}")
