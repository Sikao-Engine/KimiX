"""Model-facing ``tool_search`` and ``mcp_invoke`` tools for deferred extension schemas."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import orjson
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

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
    server: SkipJsonSchema[str | None] = Field(
        default=None,
        description="Optional server or plugin namespace filter (e.g. 'github' or 'mcp__github').",
    )
    exact_name: str | None = Field(
        default=None,
        description="Optional exact tool name to fetch its complete JSON schema directly.",
    )
    page: SkipJsonSchema[int] = Field(
        default=1, ge=1, description="1-based page number for paginated results."
    )
    page_size: SkipJsonSchema[int] = Field(
        default=5,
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


_MAX_TOOL_SEARCH_CHARS = 4000
_MAX_SUMMARY_PARAMS = 12
_MAX_COMPACT_DESC = 160
_TRIM_DROP_KEYS = frozenset({"title", "examples", "$defs", "definitions", "$schema", "$id", "$comment"})


def _trim_schema(value: Any, *, max_desc: int = 200, drop_metadata: bool = False) -> Any:
    """Recursively truncate schema descriptions and drop non-essential metadata."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            if drop_metadata and key in _TRIM_DROP_KEYS:
                continue
            if key == "description" and isinstance(child, str) and len(child) > max_desc:
                out[key] = child[: max_desc - 1].rstrip() + "…"
            else:
                out[key] = _trim_schema(
                    child, max_desc=max_desc, drop_metadata=drop_metadata
                )
        return out
    if isinstance(value, list):
        return [
            _trim_schema(item, max_desc=max_desc, drop_metadata=drop_metadata)
            for item in value
        ]
    return value


def _summarize_parameters(schema: dict[str, Any]) -> dict[str, str]:
    """Compact a JSON schema into a short ``{param: "<type> (required)"}`` map."""
    if not isinstance(schema, dict):
        return {}
    props = schema.get("properties")
    if not isinstance(props, dict):
        return {}
    required = set(schema.get("required") or [])
    summary: dict[str, str] = {}
    items = list(props.items())
    for name, prop in items[:_MAX_SUMMARY_PARAMS]:
        ptype = "any"
        if isinstance(prop, dict):
            t = prop.get("type")
            if isinstance(t, str):
                ptype = t
            elif isinstance(t, list):
                ptype = "|".join(str(x) for x in t)
            elif isinstance(prop.get("anyOf"), list):
                types = [
                    str(x.get("type"))
                    for x in prop["anyOf"]
                    if isinstance(x, dict) and x.get("type")
                ]
                if types:
                    ptype = "|".join(types)
            if prop.get("enum"):
                ptype += " enum"
        summary[str(name)] = f"{ptype} (required)" if name in required else ptype
    if len(items) > _MAX_SUMMARY_PARAMS:
        summary["..."] = f"+{len(items) - _MAX_SUMMARY_PARAMS} more"
    return summary


def _short_description(text: str) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return ""
    first = cleaned.split(". ", 1)[0]
    if len(first) > _MAX_COMPACT_DESC:
        first = first[: _MAX_COMPACT_DESC - 1].rstrip() + "…"
    return first


def _format_entry(entry: ToolSearchEntry, score: float | None = None) -> dict[str, Any]:
    """Full schema entry (used for ``exact_name`` lookups)."""
    payload: dict[str, Any] = {
        "name": entry.name,
        "server": entry.server,
        "source": entry.source,
        "tier": "second_class" if entry.second_class else "deferred",
        "description": entry.description,
        "parameters": _trim_schema(entry.parameters, max_desc=200),
    }
    if score is not None:
        payload["score"] = score
    return payload


def _format_entry_compact(
    entry: ToolSearchEntry, score: float | None = None
) -> dict[str, Any]:
    """Compact search-hit entry: short description + summarized parameters."""
    payload: dict[str, Any] = {
        "name": entry.name,
        "server": entry.server,
        "source": entry.source,
        "tier": "second_class" if entry.second_class else "deferred",
        "description": _short_description(entry.description),
        "params": _summarize_parameters(entry.parameters),
    }
    if score is not None:
        payload["score"] = score
    return payload


def _shrink_payload_entry(entry: dict[str, Any]) -> dict[str, Any]:
    out = dict(entry)
    desc = out.get("description")
    if isinstance(desc, str) and len(desc) > _MAX_COMPACT_DESC:
        out["description"] = desc[: _MAX_COMPACT_DESC - 1].rstrip() + "…"
    if "parameters" in out:
        out["parameters"] = _trim_schema(
            out["parameters"], max_desc=80, drop_metadata=True
        )
    return out


def _serialize_capped(payload: dict[str, Any]) -> str:
    """Serialize *payload* as JSON capped at ``_MAX_TOOL_SEARCH_CHARS``."""
    raw = orjson.dumps(payload).decode("utf-8")
    if len(raw) <= _MAX_TOOL_SEARCH_CHARS:
        return raw
    payload = dict(payload)
    tools = payload.get("tools")
    if isinstance(tools, list):
        payload["tools"] = [
            _shrink_payload_entry(t) if isinstance(t, dict) else t for t in tools
        ]
        raw = orjson.dumps(payload).decode("utf-8")
        while len(raw) > _MAX_TOOL_SEARCH_CHARS and len(payload["tools"]) > 1:
            payload["tools"] = payload["tools"][:-1]
            payload["truncated"] = True
            payload["hint"] = (
                "Use exact_name or narrower query/page_size to inspect remaining tools."
            )
            raw = orjson.dumps(payload).decode("utf-8")
    if len(raw) > _MAX_TOOL_SEARCH_CHARS:
        payload["truncated"] = True
        payload.setdefault(
            "hint", "Use exact_name or narrower query/page_size to inspect remaining tools."
        )
        raw = orjson.dumps(payload).decode("utf-8")
    # Deep-compact huge single schemas: shorten descriptions and drop trailing
    # optional properties until the payload fits.
    for desc_len, max_props in ((80, 12), (40, 8), (0, 6), (0, 4), (0, 2)):
        if len(raw) <= _MAX_TOOL_SEARCH_CHARS:
            break
        compacted: list[Any] = []
        for item in payload.get("tools") or []:
            if not isinstance(item, dict):
                compacted.append(item)
                continue
            entry = dict(item)
            desc = entry.get("description")
            if isinstance(desc, str):
                entry["description"] = desc[:desc_len] if desc_len else ""
            params = entry.get("parameters")
            if isinstance(params, dict):
                params = _trim_schema(
                    params, max_desc=desc_len, drop_metadata=True
                )
                props = params.get("properties")
                if isinstance(props, dict) and len(props) > max_props:
                    required = list(params.get("required") or [])
                    keep: list[str] = []
                    for req in required:
                        if req in props and req not in keep:
                            keep.append(req)
                    for key in props:
                        if len(keep) >= max_props:
                            break
                        if key not in keep:
                            keep.append(key)
                    params["properties"] = {
                        key: props[key] for key in keep if key in props
                    }
                    params["required"] = [
                        req for req in required if req in params["properties"]
                    ]
                entry["parameters"] = params
            compacted.append(entry)
        payload["tools"] = compacted
        raw = orjson.dumps(payload).decode("utf-8")
    if len(raw) > _MAX_TOOL_SEARCH_CHARS:
        raw = raw[: _MAX_TOOL_SEARCH_CHARS - 3] + "..."
    return raw


# Every second-class tool (builtin demotions + extension deferrals) is named
# in the description: a tool the model cannot see and cannot find by name is
# unreachable.  20 names still keep the description under 700 chars.
_MAX_NAMED_SECOND_CLASS = 20


def build_tool_search_description(
    second_class_names: Sequence[str],
    *,
    include_mcp_hint: bool = False,
) -> str:
    """Compose the model-facing ``tool_search`` description from the live toolset.

    This is the *always-present* discovery channel for second-class tools: the
    names come from the same set that drives the withholding, so the mention
    exists exactly when it is true, and it reaches every host/path that sends a
    tool list (main loop, ``btw`` side questions, subagents, wire/SDK/MCP hosts) —
    even the ones that never render ``<deferred-tools-catalog>``.
    """
    description = (
        "Search withheld tool schemas by keyword `query`, server/plugin namespace, or "
        "`exact_name` to inspect their full JSON schema before calling them."
    )
    names = [name for name in second_class_names if name]
    if names:
        shown = names[:_MAX_NAMED_SECOND_CLASS]
        listed = ", ".join(f"`{name}`" for name in shown)
        if len(names) > len(shown):
            listed += (
                f" … and {len(names) - len(shown)} more "
                "(an empty `query` lists everything)"
            )
        description += (
            f" Second-class tools are withheld from your tool list until you search for "
            f"them: {listed}. Calling one of them before `tool_search` is rejected — "
            "search first, then call it directly by name."
        )
    if include_mcp_hint:
        description += " Deferred MCP/plugin tools are executed via `mcp_invoke`."
    return description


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
        # Build the description from the tools already loaded: the very first
        # schema sent to the model must already name them.
        self.refresh_description(
            second_class=sorted(toolset.second_class_tools),
            include_mcp_hint=toolset.find("mcp_invoke") is not None,
        )

    def refresh_description(
        self,
        *,
        second_class: Sequence[str],
        include_mcp_hint: bool,
    ) -> bool:
        """Rebuild the description from the live second-class set.

        Returns ``True`` when it changed.  The rendered ``_base`` schema (what
        ``tools``/``sorted_tools``/``LLMToolsSnapshot`` serialise) is updated too,
        so the next prefix-freeze window sends the new text.
        """
        description = build_tool_search_description(
            second_class,
            include_mcp_hint=include_mcp_hint,
        )
        if description == self.description:
            return False
        self.description = description
        self._base = self._base.model_copy(update={"description": description})
        return True

    async def __call__(self, params: ToolSearchParams) -> ToolReturnValue:
        # Build/read the BM25 index OFF the event loop: constructing it imports
        # ``kimix.retrieval`` (hence numpy) and tokenizes every extension tool.
        # Doing that inline froze the loop for tens of seconds on a cold first
        # ``tool_search`` — the LLM stream stopped being drained and the CLI
        # looked stuck right after the tool call.
        index = await self._toolset.aget_tool_search_index()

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
            return self._ok(
                payload={
                    "mode": "exact",
                    "total_matches": 1,
                    "tools": [_format_entry(entry)],
                },
                entries=[entry],
                brief=f"Found schema for {entry.name}",
            )

        if params.server and not params.query.strip():
            entries, total = index.list_server(
                params.server, page=params.page, page_size=params.page_size
            )
            return self._ok(
                payload={
                    "mode": "server",
                    "server": params.server,
                    "page": params.page,
                    "page_size": params.page_size,
                    "total_matches": total,
                    "tools": [_format_entry_compact(e) for e in entries],
                    "schema_hint": "Use tool_search(exact_name='<name>') for full parameter schema if needed.",
                },
                entries=entries,
                brief=f"Listed {len(entries)}/{total} tools for {params.server}",
            )

        hits, total = index.search(
            params.query,
            server=params.server,
            page=params.page,
            page_size=params.page_size,
        )
        return self._ok(
            payload={
                "mode": "search",
                "query": params.query,
                "server": params.server,
                "page": params.page,
                "page_size": params.page_size,
                "total_matches": total,
                "tools": [_format_entry_compact(h.entry, score=h.score) for h in hits],
                "schema_hint": "Use tool_search(exact_name='<name>') for full parameter schema if needed.",
            },
            entries=[h.entry for h in hits],
            brief=f"Found {len(hits)}/{total} matching tools",
        )

    def _ok(
        self,
        *,
        payload: dict[str, Any],
        entries: Sequence[ToolSearchEntry],
        brief: str,
    ) -> ToolOk:
        """Return a search page and open the gate for the second-class tools it lists."""
        activated = self._toolset.activate([entry.name for entry in entries])
        if activated:
            payload["activated"] = activated
            payload["next"] = (
                f"Call `{activated[0]}` directly with the parameters above; "
                "no further tool_search needed."
            )
            brief = f"{brief} (activated: {len(activated)})"
        return ToolOk(
            output=_serialize_capped(payload),
            brief=brief,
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
        if self._toolset.is_second_class(resolved):
            return ToolError(
                output="",
                message=(
                    f"`{resolved}` is a second-class tool: call `tool_search` first, then "
                    f"call `{resolved}` directly. `mcp_invoke` is only for deferred "
                    "MCP/plugin tools."
                ),
                brief="Call tool_search first",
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
    "build_tool_search_description",
]
