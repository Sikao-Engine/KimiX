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
_MAX_COMPACT_DESC = 160
_EXACT_NAME_NEXT_HINT = (
    'Run tool_search(exact_name="<name>") for the tool(s) you want to unlock '
    "and get their full schema."
)
_TRIM_DROP_KEYS = frozenset({"title", "examples", "$defs", "definitions", "$schema", "$id", "$comment"})


def _trim_schema(
    value: Any, *, max_desc: int | None = 200, drop_metadata: bool = False
) -> Any:
    """Drop non-essential metadata keys and optionally truncate descriptions.

    ``max_desc=None`` keeps every description verbatim (``exact_name`` mode);
    only redundant ``title``/``$defs`` metadata is stripped via ``drop_metadata``.
    """
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            if drop_metadata and key in _TRIM_DROP_KEYS:
                continue
            if (
                key == "description"
                and isinstance(child, str)
                and max_desc is not None
                and len(child) > max_desc
            ):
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
        "parameters": _trim_schema(
            entry.parameters, max_desc=None, drop_metadata=True
        ),
    }
    if score is not None:
        payload["score"] = score
    return payload


def _format_entry_compact(
    entry: ToolSearchEntry, score: float | None = None
) -> dict[str, Any]:
    """Compact search-hit entry: name, brief description, and namespace only."""
    payload: dict[str, Any] = {
        "name": entry.name,
        "brief_description": _short_description(entry.description),
        "namespace": entry.server,
    }
    if score is not None:
        payload["score"] = score
    return payload


def _truncate_description_fields(
    value: Any, max_desc: int, *, omit_empty: bool = False
) -> Any:
    """Return a copy with only ``description`` string values shortened/omitted.

    Never removes or renames property keys (including a parameter literally
    named ``description``, whose schema value is a dict rather than a string).
    """
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, child in value.items():
            if key == "description" and isinstance(child, str):
                if omit_empty:
                    continue
                if len(child) > max_desc:
                    out[key] = (
                        child[: max(0, max_desc - 1)].rstrip() + "…"
                        if max_desc > 0
                        else ""
                    )
                else:
                    out[key] = child
            else:
                out[key] = _truncate_description_fields(
                    child, max_desc, omit_empty=omit_empty
                )
        return out
    if isinstance(value, list):
        return [
            _truncate_description_fields(item, max_desc, omit_empty=omit_empty)
            for item in value
        ]
    return value


def _more_tool_entry(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {"name": str(item), "brief_description": ""}
    brief = item.get("brief_description")
    if not isinstance(brief, str) or not brief:
        brief = _short_description(str(item.get("description") or ""))
    return {"name": item.get("name", ""), "brief_description": brief}


def _fits_budget(candidate: dict[str, Any]) -> str | None:
    raw = orjson.dumps(candidate).decode("utf-8")
    return raw if len(raw) <= _MAX_TOOL_SEARCH_CHARS else None


def _fit_exact_entry_payload(base: dict[str, Any], entry: dict[str, Any]) -> str:
    """Fit a single full-schema entry without ever dropping property keys."""
    for cap in (1200, 600, 300, 150, 80, 40, 16, 0):
        cand_entry = _truncate_description_fields(
            entry, cap, omit_empty=(cap == 0)
        )
        cand_entry["schema_truncated"] = True
        cand = dict(base)
        cand["tools"] = [cand_entry]
        raw = _fits_budget(cand)
        if raw is not None:
            return raw
    # Pathological schema whose property names alone exceed the byte budget:
    # still emit valid JSON (never a sliced JSON string) and say so explicitly.
    fallback = {
        "mode": base.get("mode", "exact"),
        "truncated": True,
        "schema_truncated": True,
        "tools": [{"name": entry.get("name", "")}],
        "hint": (
            "Schema exceeds tool_search size limit even without descriptions; "
            "narrow the tool's parameter surface."
        ),
    }
    return orjson.dumps(fallback).decode("utf-8")


def _serialize_capped(payload: dict[str, Any]) -> str:
    """Serialize *payload* as valid JSON capped at ``_MAX_TOOL_SEARCH_CHARS``.

    Never slices the serialized JSON text. When ``tools`` overflows the budget,
    packs entries into ``tools`` up to budget and lists the remaining tools as
    compact ``{name, brief_description}`` records in ``more_tools``.
    """
    raw = orjson.dumps(payload).decode("utf-8")
    if len(raw) <= _MAX_TOOL_SEARCH_CHARS:
        return raw

    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return orjson.dumps(
            {"truncated": True, "hint": "Result too large; narrow the request."}
        ).decode("utf-8")

    base = {
        k: v
        for k, v in payload.items()
        if k not in ("tools", "more_tools", "schema_hint")
    }
    if isinstance(base.get("query"), str) and len(base["query"]) > 200:
        base["query"] = base["query"][:197] + "..."

    if payload.get("mode") == "exact" or (
        len(tools) == 1 and isinstance(tools[0], dict) and "parameters" in tools[0]
    ):
        first = tools[0] if isinstance(tools[0], dict) else {"name": str(tools[0])}
        return _fit_exact_entry_payload(base, first)

    base.pop("truncated", None)
    base.pop("hint", None)
    hint_text = (
        'Overflow listed in more_tools. Run tool_search(exact_name="<name>") '
        "to unlock a tool and get their full schema."
    )
    more_all: list[dict[str, Any]] = []
    for item in tools:
        m = _more_tool_entry(item)
        brief = m.get("brief_description")
        if isinstance(brief, str) and len(brief) > 80:
            m["brief_description"] = brief[:79].rstrip() + "…"
        more_all.append(m)

    # Pick the largest full-entry prefix `tools[:k]` such that every remaining
    # item also fits in `more_tools` — so no matched tool is ever silently lost.
    for k in range(len(tools), -1, -1):
        cand = dict(base)
        cand["tools"] = tools[:k]
        if k < len(tools):
            cand["truncated"] = True
            cand["more_tools"] = more_all[k:]
            cand["hint"] = hint_text
        raw = _fits_budget(cand)
        if raw is not None:
            return raw

    # Extreme overflow where even tools=[] + all more_tools entries cannot fit:
    # pack more_tools entries one by one under exact size checks (always valid JSON).
    out: dict[str, Any] = dict(base)
    out["tools"] = []
    out["truncated"] = True
    out["more_tools"] = []
    out["hint"] = hint_text
    packed_more: list[dict[str, Any]] = []
    for item in more_all:
        cand = dict(out)
        cand["more_tools"] = [*packed_more, item]
        if _fits_budget(cand) is None:
            break
        packed_more.append(item)
    out["more_tools"] = packed_more
    raw = _fits_budget(out)
    if raw is not None:
        return raw
    return orjson.dumps(
        {
            "truncated": True,
            "tools": [],
            "more_tools": [],
            "hint": hint_text[:200],
        }
    ).decode("utf-8")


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
        "`exact_name`. Only `exact_name` unlocks a second-class tool and returns its full schema."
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
            f" Second-class tools are withheld from your tool list: {listed}. Calling one "
            "before `tool_search` is rejected — `query` lists candidates; run "
            '`tool_search(exact_name="<name>")` to unlock and get the full schema.'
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
                activate=True,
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
                    "next": _EXACT_NAME_NEXT_HINT,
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
                "next": _EXACT_NAME_NEXT_HINT,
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
        activate: bool = False,
    ) -> ToolOk:
        """Return a search page; only ``exact_name`` opens the second-class call gate."""
        if activate:
            activated = self._toolset.activate([entry.name for entry in entries])
            payload["activated"] = activated
            if activated:
                payload["next"] = (
                    f"Call `{activated[0]}` directly with the parameters above; "
                    "no further tool_search needed."
                )
                brief = f"{brief} (activated: {len(activated)})"
            elif entries:
                name = entries[0].name
                if self._toolset.is_second_class(name):
                    payload["next"] = (
                        f"Call `{name}` directly with the parameters above "
                        "(it is already unlocked)."
                    )
                elif self._toolset.find("mcp_invoke") is not None and entries[0].deferred:
                    payload["next"] = (
                        f"Call deferred tool `{name}` via `mcp_invoke` "
                        "with the parameters above."
                    )
                else:
                    payload["next"] = (
                        f"Call `{name}` directly with the parameters above."
                    )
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
                    f"`{resolved}` is a second-class tool: call `tool_search(exact_name=\"{resolved}\")` "
                    f"first, then call `{resolved}` directly. `mcp_invoke` is only for deferred "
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
