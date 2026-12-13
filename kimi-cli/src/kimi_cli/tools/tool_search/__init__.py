"""Model-facing ``tool_search`` and ``mcp_invoke`` tools for deferred extension schemas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import orjson
from pydantic import BaseModel, Field

from kimi_cli.tools.tool_search.index import ToolSearchEntry, ToolSearchIndex
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

if TYPE_CHECKING:
    from kimi_cli.soul.toolset import KimiToolset


class ToolSearchParams(BaseModel):
    query: str = Field(
        default="",
        description=(
            "Natural-language or keyword search query over deferred MCP/plugin tool names, "
            "server names, descriptions, and parameters."
        ),
    )
    server: str | None = Field(
        default=None,
        description="Optional server or plugin namespace filter (e.g. 'github' or 'mcp__github').",
    )
    exact_name: str | None = Field(
        default=None,
        description="Optional exact tool name to fetch its complete JSON schema directly.",
    )
    page: int = Field(default=1, ge=1, description="1-based page number for paginated results.")
    page_size: int = Field(
        default=10,
        ge=1,
        le=25,
        description="Maximum tools returned per page (1-25).",
    )


class MCPInvokeParams(BaseModel):
    tool_name: str = Field(
        description=(
            "Full deferred tool name (e.g. 'mcp__github__list_issues') or an unambiguous "
            "short name returned by tool_search."
        ),
    )
    arguments: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON object of arguments matching the target tool's parameters schema.",
    )


def _format_entry(entry: ToolSearchEntry, score: float | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": entry.name,
        "server": entry.server,
        "source": entry.source,
        "description": entry.description,
        "parameters": entry.parameters,
    }
    if score is not None:
        payload["score"] = score
    return payload


class ToolSearchTool(CallableTool2[ToolSearchParams]):
    name: str = "tool_search"
    description: str = (
        "Search deferred MCP and plugin tools by keyword, server namespace, or exact name "
        "to inspect their full JSON schemas before calling them via `mcp_invoke`."
    )
    params: type[ToolSearchParams] = ToolSearchParams

    def __init__(self, toolset: KimiToolset) -> None:
        super().__init__()
        self._toolset = toolset

    async def __call__(self, params: ToolSearchParams) -> ToolReturnValue:
        index = self._toolset.get_tool_search_index()

        if params.exact_name:
            entry = index.get_exact(params.exact_name.strip())
            if entry is None:
                return ToolError(
                    output="",
                    message=(
                        f"Tool `{params.exact_name}` was not found among searchable extension tools. "
                        "Try a broader `query` or list a `server` namespace."
                    ),
                    brief="Tool not found",
                )
            payload = {
                "mode": "exact",
                "total_matches": 1,
                "tools": [_format_entry(entry)],
            }
            return ToolOk(
                output=orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode("utf-8"),
                brief=f"Found schema for {entry.name}",
            )

        if params.server and not params.query.strip():
            entries, total = index.list_server(
                params.server, page=params.page, page_size=params.page_size
            )
            payload = {
                "mode": "server",
                "server": params.server,
                "page": params.page,
                "page_size": params.page_size,
                "total_matches": total,
                "tools": [_format_entry(e) for e in entries],
            }
            return ToolOk(
                output=orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode("utf-8"),
                brief=f"Listed {len(entries)}/{total} tools for {params.server}",
            )

        hits, total = index.search(
            params.query,
            server=params.server,
            page=params.page,
            page_size=params.page_size,
        )
        payload = {
            "mode": "search",
            "query": params.query,
            "server": params.server,
            "page": params.page,
            "page_size": params.page_size,
            "total_matches": total,
            "tools": [_format_entry(h.entry, score=h.score) for h in hits],
        }
        return ToolOk(
            output=orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode("utf-8"),
            brief=f"Found {len(hits)}/{total} matching tools",
        )


class MCPInvokeTool(CallableTool2[MCPInvokeParams]):
    name: str = "mcp_invoke"
    description: str = (
        "Execute a deferred MCP or plugin tool by name with JSON arguments. "
        "Use `tool_search` first to discover the tool name and required parameters."
    )
    params: type[MCPInvokeParams] = MCPInvokeParams

    def __init__(self, toolset: KimiToolset) -> None:
        super().__init__()
        self._toolset = toolset

    async def __call__(self, params: MCPInvokeParams) -> ToolReturnValue:
        requested = params.tool_name.strip()
        if not requested:
            return ToolError(
                output="",
                message="tool_name must not be empty.",
                brief="Missing tool_name",
            )
        if requested in ("mcp_invoke", "tool_search"):
            return ToolError(
                output="",
                message=f"Call `{requested}` directly instead of through `mcp_invoke`.",
                brief="Invalid target tool",
            )
        resolved = self._toolset.resolve_mcp_alias(requested)
        if resolved is None:
            return ToolError(
                output="",
                message=(
                    f"Tool `{requested}` is not registered or is ambiguous across multiple servers. "
                    "Use `tool_search` to find the exact namespaced tool name."
                ),
                brief="Tool unavailable",
            )
        if self._toolset.is_hidden(resolved):
            return ToolError(
                output="",
                message=f"Tool `{resolved}` is currently unavailable (hidden/removed mid-session).",
                brief="Tool unavailable",
            )
        return await self._toolset.handle_direct(
            resolved,
            params.arguments,
            bypass_step_dedup=True,
            check_hidden=True,
        )


__all__ = [
    "MCPInvokeParams",
    "MCPInvokeTool",
    "ToolSearchEntry",
    "ToolSearchIndex",
    "ToolSearchParams",
    "ToolSearchTool",
]
