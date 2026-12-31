import inspect
import time
from typing import Any, ClassVar, override

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from kimi_cli.config import Config
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.file.output_utils import resolve_max_context_size
from kimi_cli.tools.result_dedup_cache import (
    DEFAULT_WEB_SEARCH_TTL_SECONDS,
    DedupEntry,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_dedup_ttl,
    get_result_dedup_cache,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kimi_cli.tools.utils import ToolResultBuilder
from kimi_cli.utils.logging import logger as _logging_logger
from kosong.tooling import CallableTool2, ToolReturnValue

# Module-level ``logger`` attribute kept so tests can patch
# ``kimi_cli.tools.web.search.logger``.
logger = _logging_logger


def __getattr__(name: str) -> Any:
    """Lazily resolve ``aiohttp``-based helpers (kept monkeypatchable in tests)."""
    if name == "new_client_session":
        from kimi_cli.utils.aiohttp import new_client_session

        return new_client_session
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class Params(BaseModel):
    query: str = Field(description="The search query.")
    limit: int = Field(
        description="Results to return (1-20). Prefer a specific query.",
        default=5,
        ge=1,
        le=20,
    )
    include_content: bool = Field(
        description="Include full page content (more tokens).",
        default=False,
    )
    force_reread: SkipJsonSchema[bool] = Field(
        default=False,
        description="Bypass web search dedup cache and search again.",
    )


class SearchResult(BaseModel):
    site_name: str
    title: str
    url: str
    snippet: str
    content: str = ""
    date: str = ""
    icon: str = ""
    mime: str = ""


class Response(BaseModel):
    search_results: list[SearchResult]


class SearchWeb(CallableTool2[Params]):
    name: str = "web_search"
    brief_description: ClassVar[str] = "Search the web for current information."
    description: str = (
        "Search the web for current information. "
        "Returns a summary answer and source URLs."
    )
    params: type[Params] = Params

    def __init__(self, config: Config, runtime: Runtime):
        super().__init__()
        import kimi_cli.tools.web.providers as providers

        # Importing the providers module self-registers the ddgs/local
        # providers; register the Kimi service provider only when a search
        # service is configured.
        if config.services.search is not None:
            if providers.service_type(config.services.search) == "deepseek":
                providers.register_provider(
                    providers.DeepseekServiceProvider(config, runtime)
                )
            else:
                providers.register_provider(
                    providers.KimiServiceProvider(config, runtime)
                )
        if providers.get_active_search_provider(config) is None:
            raise SkipThisTool()
        self._config = config
        self._runtime = runtime

    @override
    async def __call__(self, params: Params) -> ToolReturnValue:
        from kimi_cli.tools.web.providers import get_active_search_provider

        builder = ToolResultBuilder(
            max_line_length=None,
            max_context_size=resolve_max_context_size(self._runtime),
        )

        provider = get_active_search_provider(self._config)
        if provider is None:
            return builder.error(
                "Search service not configured; try another search method.",
                brief="Search service not configured",
            )

        session = getattr(self._runtime, "session", None)
        context_obj, turn_id, current_history_len = get_active_context_info(
            self._runtime
        )
        dedup_cache = (
            get_result_dedup_cache(session)
            if context_obj is not None and dedup_enabled(self._runtime)
            else None
        )
        runtime_scope = make_runtime_scope(self._runtime)
        normalized_query = " ".join(params.query.lower().split())
        key = (
            runtime_scope,
            normalized_query,
            params.limit,
            params.include_content,
        )
        force_reread = bool(getattr(params, "force_reread", False))
        ttl = get_dedup_ttl(
            self._runtime,
            "web_search_dedup_ttl_seconds",
            DEFAULT_WEB_SEARCH_TTL_SECONDS,
        )
        if dedup_cache is not None and not force_reread:
            try:
                entry = dedup_cache.lookup(
                    "web_search",
                    key,
                    current_history_len=current_history_len,
                    ttl_seconds=ttl,
                )
            except Exception:
                entry = None
            if entry is not None:
                age_s = max(0.0, time.monotonic() - entry.created_at)
                pointer = format_dedup_pointer(
                    "web_search",
                    entry,
                    verb="already searched",
                    extra=f", {age_s:.0f}s ago",
                )
                saved = record_dedup_saved_tokens(
                    session,
                    "web_search",
                    original_tokens=entry.tokens,
                    pointer_text=pointer,
                )
                builder.write(pointer)
                return builder.ok(
                    message=(
                        f"Web search results already in context from turn "
                        f"{entry.turn} ({age_s:.0f}s ago; deduplicated; "
                        f"saved ~{saved} tokens)."
                    ),
                    brief="Web search unchanged (cached)",
                )

        # ``provider_any`` keeps the call untyped so sync and async providers
        # with different optional kwargs (e.g. ``include_content``) both work.
        provider_any: Any = provider
        if params.include_content:
            result: Any = provider_any.search(
                params.query, params.limit, include_content=True
            )
        else:
            result = provider_any.search(params.query, params.limit)

        if inspect.iscoroutine(result):
            result = await result

        if not result.get("success"):
            return builder.error(
                result.get("error", "Search failed"),
                brief="Search failed",
            )

        data: Any = result.get("data") or {}
        web_items: Any = data.get("web", []) or []
        for i, item in enumerate(web_items):
            if i > 0:
                builder.write("---\n\n")
            builder.write(
                f"Title: {item.get('title', '')}\nDate: {item.get('date', '')}\n"
                f"URL: {item.get('url', '')}\nSummary: {item.get('description', '')}\n\n"
            )
            content = item.get("content") or ""
            if content:
                builder.write(f"{content}\n\n")

        response = builder.ok()
        if dedup_cache is not None:
            try:
                output_text = (
                    response.output if isinstance(response.output, str) else ""
                )
                lines_count = output_text.count("\n") + (
                    1 if output_text and not output_text.endswith("\n") else 0
                )
                bytes_count = len(output_text.encode("utf-8", errors="replace"))
                from kimi_cli.utils.tokens import count_tokens

                tokens = int(count_tokens(output_text))
                dedup_cache.record(
                    DedupEntry(
                        key=key,
                        namespace="web_search",
                        runtime_scope=runtime_scope,
                        content_xxh64=compute_text_xxh64(output_text),
                        turn=dedup_cache.turn_number(turn_id),
                        history_len=current_history_len or 0,
                        lines=lines_count,
                        bytes_count=bytes_count,
                        tokens=tokens,
                        meta={
                            "query": params.query,
                            "normalized_query": normalized_query,
                        },
                    )
                )
            except Exception:
                pass
        return response
