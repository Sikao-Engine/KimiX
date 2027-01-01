"""Second-class (deferred) builtin tools, discoverable through `tool_search`.

A tool that declares ``first_class = False`` is *second class*:

* its schema never reaches the initial tool list (independent of the
  ``tool_search_deferral_*`` extension thresholds);
  * it is discoverable through ``tool_search``; at session start the model sees its
    name (in the ``tool_search`` description) and its ``brief_description`` (in
    ``<deferred-tools-catalog>``), never the full description/schema;
* calling it directly **before** ``tool_search`` is rejected without running any
  tool logic, and the rejection teaches the caller to search first.

Covers the whole matrix: exclusion, registration, the gate, activation, PTC /
``mcp_invoke`` bypasses, hidden tools, the catalog budget, ``/clear`` and the
prefix-freeze invariants.
"""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, override

import orjson
import pytest
from pydantic import BaseModel, Field

from kimi_cli.soul.prefix_freeze import PrefixFreezeWindow
from kimi_cli.soul.toolset import KimiToolset, MCPTool
from kimi_cli.tools.tool_search import (
    MCPInvokeTool,
    ToolSearchTool,
    build_tool_search_description,
)
from kimi_cli.utils.tokens import count_tokens, count_tool_tokens
from kimi_cli.wire.types import ToolCall, ToolResult
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue

REPO_ROOT = Path(__file__).resolve().parents[3]


# ── fake tools ───────────────────────────────────────────────────────────────


class _EchoParams(BaseModel):
    text: str = ""


class _SpyTool(CallableTool2[_EchoParams]):
    """A tool that records every invocation of its ``__call__``."""

    name: ClassVar[str] = "spy"
    description: ClassVar[str] = "A spy tool."
    params: type[_EchoParams] = _EchoParams
    first_class: ClassVar[bool] = True

    def __init__(self, name: str, description: str, calls: list[str]) -> None:
        super().__init__(name=name, description=description)
        self._calls = calls

    @override
    async def __call__(self, params: _EchoParams) -> ToolReturnValue:
        self._calls.append(self.name)
        return ToolOk(output=f"{self.name}:{params.text}", brief=f"{self.name} ok")


class _SecondClassSpyTool(_SpyTool):
    """The same spy, declared second class (its schema is withheld)."""

    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Research the workspace."


class _RichParams(BaseModel):
    """A deliberately rich schema: second-class withholding must actually pay off."""

    repository: str = Field(description="Owner and repository name in 'owner/repo' form.")
    branch: str = Field(default="main", description="Target branch for the operation.")
    filter_expr: str = Field(default="", description="Optional query filter expression.")
    limit: int = Field(default=50, description="Maximum number of records to return.")
    include_archived: bool = Field(default=False, description="Include archived items.")
    dry_run: bool = Field(default=False, description="Plan the change without applying it.")


class _RichTool(CallableTool2[_RichParams]):
    params: type[_RichParams] = _RichParams
    brief_description: ClassVar[str] = "Inspect repository resources."
    description: str = (
        "Inspect and mutate repository resources with structured filters, pagination "
        "and a dry-run mode. Use this for auditing, migrations and bulk updates."
    )

    def __init__(self, name: str, *, first_class: bool = True) -> None:
        super().__init__(name=name)
        self.first_class = first_class

    @override
    async def __call__(self, params: _RichParams) -> ToolReturnValue:
        return ToolOk(output="ok", brief="ok")


@dataclass
class _Workspace:
    toolset: KimiToolset
    calls: list[str] = field(default_factory=list)


def _workspace(*, first_class: bool = True, second_class: bool = True) -> _Workspace:
    toolset = KimiToolset()
    calls: list[str] = []
    if first_class:
        toolset.add(_SpyTool("read", "Read a file.", calls), source="builtin")
    if second_class:
        toolset.add(
            _SecondClassSpyTool("research", "Deep research over the workspace.", calls),
            source="builtin",
        )
    return _Workspace(toolset=toolset, calls=calls)


def _call(name: str, arguments: dict[str, Any], call_id: str = "tc-1") -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(arguments).decode("utf-8")
        ),
    )


async def _handle(toolset: KimiToolset, tool_call: ToolCall) -> ToolResult:
    result = toolset.handle(tool_call)
    if isinstance(result, asyncio.Task):
        return await result
    return result


def _tool_names(tools: list[Any]) -> set[str]:
    return {tool.name for tool in tools}


def _search_tool(toolset: KimiToolset) -> ToolSearchTool:
    tool = toolset.find("tool_search")
    assert isinstance(tool, ToolSearchTool), "tool_search is not registered"
    return tool


# ── 1. exclusion from the initial schemas ────────────────────────────────────


def test_second_class_tool_excluded_from_initial_schemas() -> None:
    ws = _workspace()
    toolset = ws.toolset

    assert "research" not in _tool_names(toolset.tools)
    assert "research" not in _tool_names(toolset.sorted_tools)
    assert "research" in _tool_names(toolset.all_registered_tools())
    assert toolset.is_second_class("research") is True
    assert toolset.is_deferred("research") is True
    assert "research" in toolset.deferred_tools
    # A first-class tool keeps its schema inline and is not "deferred".
    assert "read" in _tool_names(toolset.tools)
    assert toolset.is_deferred("read") is False

    # The catalog names each builtin second-class tool with its brief summary;
    # the full description + schema stay withheld behind `tool_search`.
    catalog = toolset.render_deferred_catalog()
    assert "`research`" in catalog
    assert "Research the workspace." in catalog
    assert "Deep research over the workspace." not in catalog

    entry = toolset.get_tool_search_index().get_exact("research")
    assert entry is not None
    assert entry.second_class is True
    assert "research" in _search_tool(toolset).base.description


# ── 2. toolset-driven registration ───────────────────────────────────────────


def test_tool_search_auto_registered_only_with_second_class_tools() -> None:
    ws = _workspace(second_class=False)
    toolset = ws.toolset
    assert toolset.find("tool_search") is None
    assert "tool_search" not in _tool_names(toolset.tools)
    assert toolset.render_deferred_catalog() == ""

    toolset.add(_SecondClassSpyTool("research", "Deep research.", ws.calls), source="builtin")
    search = _search_tool(toolset)
    assert "tool_search" in _tool_names(toolset.tools)
    assert "tool_search" in _tool_names(toolset.sorted_tools)
    assert toolset.render_deferred_catalog() != ""
    assert "research" in search.base.description


def test_registration_needs_no_agent_manifest() -> None:
    """`load_tools` with a plain dependency dict still registers `tool_search`."""
    from kimi_cli.session import Session

    toolset = KimiToolset()
    session = SimpleNamespace(custom_config={})
    toolset.load_tools(["kimi_cli.tools.subagent:list_agents"], {Session: session})
    assert toolset.is_second_class("list_agents")
    assert toolset.find("tool_search") is not None


# ── 3./4. the gate and activation ────────────────────────────────────────────


async def test_direct_call_before_tool_search_is_rejected_without_execution() -> None:
    ws = _workspace()
    result = await _handle(ws.toolset, _call("research", {"text": "legal args"}))

    assert result.return_value.is_error is True
    assert result.return_value.brief == "Call tool_search first"
    assert "tool_search" in result.return_value.message
    assert result.return_value.output == ""
    assert ws.calls == []  # no tool logic ran


async def test_capitalized_second_class_call_is_rejected_after_auto_correction() -> None:
    """A hallucinated `Research` is name-corrected first, then rejected."""
    ws = _workspace()
    result = await _handle(ws.toolset, _call("Research", {"text": "legal args"}))

    assert result.return_value.is_error is True
    assert result.return_value.brief == "Call tool_search first"
    assert "`research`" in result.return_value.message
    assert ws.calls == []


async def test_direct_call_after_tool_search_executes() -> None:
    ws = _workspace()
    toolset = ws.toolset

    search = await _handle(toolset, _call("tool_search", {"exact_name": "research"}, "tc-s"))
    assert not search.return_value.is_error
    payload = orjson.loads(search.return_value.output)
    assert payload["activated"] == ["research"]
    assert payload["tools"][0]["tier"] == "second_class"
    assert "research" in payload["next"]

    result = await _handle(toolset, _call("research", {"text": "hi"}, "tc-2"))
    assert not result.return_value.is_error
    assert ws.calls == ["research"]


async def test_exact_name_resolves_a_capitalized_class_name() -> None:
    toolset = KimiToolset()
    calls: list[str] = []
    toolset.add(_SecondClassSpyTool("broadcast", "Publish a message.", calls), source="builtin")

    result = await _handle(toolset, _call("tool_search", {"exact_name": "Broadcast"}))
    assert not result.return_value.is_error
    payload = orjson.loads(result.return_value.output)
    assert payload["tools"][0]["name"] == "broadcast"
    assert payload["activated"] == ["broadcast"]


async def test_search_page_and_server_listing_do_not_activate_hits() -> None:
    """AGENTS.md:25 — query/server list candidates only; only exact_name unlocks."""
    toolset = KimiToolset()
    calls: list[str] = []
    for name in ("research", "recall", "memory"):
        toolset.add(_SecondClassSpyTool(name, f"{name} description. Extra detail.", calls), source="builtin")

    page = await _handle(
        toolset, _call("tool_search", {"query": "deep research", "page_size": 1}, "tc-q")
    )
    assert not page.return_value.is_error
    page_payload = orjson.loads(page.return_value.output)
    listed = [entry["name"] for entry in page_payload["tools"]]
    assert listed
    assert "activated" not in page_payload
    assert "schema_hint" not in page_payload
    assert page_payload["next"] == (
        'Run tool_search(exact_name="<name>") for the tool(s) you want to unlock '
        "and get their full schema."
    )
    for entry in page_payload["tools"]:
        assert set(entry) <= {"name", "brief_description", "namespace", "score"}
        assert {"name", "brief_description", "namespace"} <= set(entry)
        assert entry["brief_description"]
    assert toolset.activated_tools == frozenset()

    # A query hit is NOT directly callable until exact_name unlocks it.
    blocked = await _handle(toolset, _call(listed[0], {"text": "hi"}, "tc-block"))
    assert blocked.return_value.is_error is True
    assert blocked.return_value.brief == "Call tool_search first"
    assert calls == []

    server = await _handle(toolset, _call("tool_search", {"server": "builtin"}, "tc-s"))
    server_payload = orjson.loads(server.return_value.output)
    assert "activated" not in server_payload
    assert "schema_hint" not in server_payload
    assert toolset.activated_tools == frozenset()

    # exact_name unlocks only the requested tool and returns its full schema.
    exact = await _handle(
        toolset, _call("tool_search", {"exact_name": listed[0]}, "tc-exact")
    )
    exact_payload = orjson.loads(exact.return_value.output)
    assert exact_payload["activated"] == [listed[0]]
    assert "parameters" in exact_payload["tools"][0]
    assert set(toolset.activated_tools) == {listed[0]}


# ── 6./7. no bypass through mcp_invoke or Python PTC ─────────────────────────


async def test_mcp_invoke_cannot_bypass_second_class_gate() -> None:
    ws = _workspace()
    ws.toolset.add(MCPInvokeTool(ws.toolset), source="builtin")

    result = await _handle(
        ws.toolset,
        _call("mcp_invoke", {"tool_name": "research", "arguments": {}}),
    )
    assert result.return_value.is_error is True
    assert result.return_value.brief == "Call tool_search first"
    assert "tool_search" in result.return_value.message
    assert ws.calls == []


async def test_ptc_handle_direct_is_gated() -> None:
    ws = _workspace()
    before = await ws.toolset.handle_direct("research", {"text": "hi"})
    assert before.is_error is True
    assert before.brief == "Call tool_search first"
    assert ws.calls == []

    await _handle(ws.toolset, _call("tool_search", {"exact_name": "research"}))
    after = await ws.toolset.handle_direct("research", {"text": "hi"})
    assert after.is_error is False
    assert ws.calls == ["research"]


async def test_handle_direct_can_opt_out_of_the_gate() -> None:
    """Programmatic hosts with their own discovery channel may bypass the gate."""
    ws = _workspace()
    result = await ws.toolset.handle_direct(
        "research", {"text": "hi"}, enforce_second_class=False
    )
    assert result.is_error is False
    assert ws.calls == ["research"]


# ── 8. hidden tools ─────────────────────────────────────────────────────────


async def test_hidden_second_class_tool_is_not_indexed_or_activatable() -> None:
    ws = _workspace()
    toolset = ws.toolset
    toolset.hide("research")

    assert toolset.get_tool_search_index().get_exact("research") is None
    assert toolset.activate(["research"]) == []
    assert toolset.is_activated("research") is False

    result = await _handle(toolset, _call("research", {"text": "hi"}))
    assert result.return_value.is_error is True
    assert result.return_value.brief == "Call tool_search first"
    assert ws.calls == []


# ── 9. `/clear` re-earns the activation ─────────────────────────────────────


async def test_reset_activation_restores_rejection() -> None:
    ws = _workspace()
    await _handle(ws.toolset, _call("tool_search", {"exact_name": "research"}))
    assert ws.toolset.is_activated("research") is True

    ws.toolset.reset_activation()
    assert ws.toolset.is_activated("research") is False

    result = await _handle(ws.toolset, _call("research", {"text": "hi"}, "tc-2"))
    assert result.return_value.is_error is True
    assert result.return_value.brief == "Call tool_search first"
    assert ws.calls == []


async def test_on_context_cleared_resets_activation(runtime: Any, tmp_path: Path) -> None:
    from kimi_cli.soul.agent import Agent
    from kimi_cli.soul.context import Context
    from kimi_cli.soul.kimisoul import KimiSoul

    ws = _workspace()
    agent = Agent(
        name="Second class test agent",
        system_prompt="Test prompt.",
        toolset=ws.toolset,
        runtime=runtime,
    )
    soul = KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))

    await _handle(ws.toolset, _call("tool_search", {"exact_name": "research"}))
    assert ws.toolset.is_activated("research") is True

    soul.on_context_cleared()
    assert ws.toolset.is_activated("research") is False


# ── 10. activation never mutates the frozen prefix ──────────────────────────


def test_activation_does_not_change_frozen_prefix() -> None:
    ws = _workspace()
    toolset = ws.toolset
    window = PrefixFreezeWindow(enabled=True)

    prompt = "Stable system prompt."
    frozen_prompt, frozen_tools = window.get_frozen(prompt, toolset.sorted_tools)
    frozen_hash = window.prefix_hash
    assert frozen_hash is not None

    assert toolset.activate(["research"]) == ["research"]

    again_prompt, again_tools = window.get_frozen(prompt, toolset.sorted_tools)
    assert again_prompt == frozen_prompt
    assert [t.name for t in again_tools] == [t.name for t in frozen_tools]
    assert window.prefix_hash == frozen_hash


# ── 11. the catalog stays cheap ─────────────────────────────────────────────


def test_second_class_catalog_is_cheap() -> None:
    toolset = KimiToolset()
    for index in range(8):
        toolset.add(_RichTool(f"second_{index}", first_class=False), source="builtin")

    baseline = count_tool_tokens([tool.base for tool in toolset.all_registered_tools()])
    hidden = count_tool_tokens(toolset.sorted_tools)
    catalog = count_tokens(toolset.render_deferred_catalog(max_tokens=2_000))
    assert hidden + catalog <= baseline * 0.2, (
        f"expected a big reduction, got hidden={hidden} catalog={catalog} baseline={baseline}"
    )


# ── 12. the worker manifest (data under test, never read by production) ─────


def test_worker_manifest_entries_are_second_class(runtime: Any) -> None:
    manifest = json.loads((REPO_ROOT / "src/kimix/agent_worker.json").read_text("utf-8"))
    entries = list(manifest["agent"]["tools"])
    expected = {
        "kimi_cli.tools.subagent:list_agents",
        "kimi_cli.tools.broadcast:Broadcast",
        "kimi_cli.tools.swarm:workflow",
        "kimi_cli.tools.computer_use:computer_use",
        "kimi_cli.tools.browser_use:browser_use",
        "kimi_cli.tools.recall:recall",
        "kimi_cli.tools.recall:memory",
        "kimi_cli.tools.research:research",
    }
    assert expected <= set(entries)

    from kimi_cli.config import Config
    from kimi_cli.session import Session
    from kimi_cli.soul.agent import BuiltinSystemPromptArgs, Runtime
    from kimi_cli.soul.approval import Approval
    from kimi_cli.soul.denwarenji import DenwaRenji
    from kimi_cli.subagents.registry import LaborMarket
    from kimi_cli.utils.environment import Environment

    deps = {
        KimiToolset: KimiToolset(),
        Runtime: runtime,
        Config: runtime.config,
        BuiltinSystemPromptArgs: runtime.builtin_args,
        Session: runtime.session,
        DenwaRenji: runtime.denwa_renji,
        Approval: runtime.approval,
        LaborMarket: runtime.labor_market,
        Environment: runtime.environment,
    }
    toolset = KimiToolset()
    tool_paths = [entry for entry in entries if entry in expected] + [
        "kimi_cli.tools.file:read"
    ]
    toolset.load_tools(tool_paths, {**deps, KimiToolset: toolset})

    registered = _tool_names(toolset.all_registered_tools())
    assert "read" in registered
    # Every second-class tool that loaded is flagged; the reverse also holds.
    assert toolset.second_class_tools == {
        name
        for name in ("list_agents", "broadcast", "workflow", "computer_use",
                     "browser_use", "recall", "memory", "research")
        if name in registered
    }
    assert "tool_search" in registered
    assert "tool_search" in _tool_names(toolset.sorted_tools)
    assert not toolset.second_class_tools & _tool_names(toolset.sorted_tools)


# ── 13. clearing extension deferral keeps `tool_search` ─────────────────────


@dataclass
class _FakeMCPClient:
    inner: _FakeMCPClient = field(init=False)

    def __post_init__(self) -> None:
        self.inner = self

    async def call_tool(self, name: str, arguments: dict[str, Any], timeout_ms: int = 30_000):
        return SimpleNamespace(is_error=False, content=[])


def _add_mcp_tools(toolset: KimiToolset, runtime: Any, count: int) -> None:
    client = _FakeMCPClient()
    for index in range(count):
        spec = SimpleNamespace(
            name=f"tool_{index}",
            description=f"Remote operation {index}.",
            inputSchema={"type": "object", "properties": {}},
        )
        toolset.add(MCPTool("server", spec, client, runtime=runtime))


def test_deferral_clear_keeps_tool_search_for_second_class(runtime: Any) -> None:
    ws = _workspace()
    toolset = ws.toolset
    _add_mcp_tools(toolset, runtime, 2)

    assert toolset.apply_extension_deferral(force=True) is True
    assert "mcp_invoke" in _tool_names(toolset.tools)
    assert "tool_search" in _tool_names(toolset.tools)

    assert toolset.apply_extension_deferral(enabled=False) is False
    assert "mcp_invoke" not in _tool_names(toolset.tools)
    # Still needed: a second-class tool must stay discoverable.
    assert "tool_search" in _tool_names(toolset.tools)


def test_deferral_clear_hides_tool_search_without_second_class(runtime: Any) -> None:
    toolset = KimiToolset()
    toolset.add(_SpyTool("read", "Read a file.", []), source="builtin")
    _add_mcp_tools(toolset, runtime, 2)

    assert toolset.apply_extension_deferral(force=True) is True
    assert "tool_search" in _tool_names(toolset.tools)

    assert toolset.apply_extension_deferral(enabled=False) is False
    assert "tool_search" not in _tool_names(toolset.tools)
    assert "mcp_invoke" not in _tool_names(toolset.tools)


# ── 14.–19. the description is the discovery channel ────────────────────────


def test_tool_search_description_names_only_loaded_second_class_tools() -> None:
    toolset = KimiToolset()
    calls: list[str] = []
    toolset.add(_SecondClassSpyTool("research", "Deep research.", calls), source="builtin")
    toolset.add(_SecondClassSpyTool("recall", "Search history.", calls), source="builtin")

    description = _search_tool(toolset).base.description
    assert "`research`" in description
    assert "`recall`" in description
    assert "computer_use" not in description
    assert "browser_use" not in description
    assert "before `tool_search` is rejected" in description


def test_tool_search_description_is_absent_without_second_class() -> None:
    toolset = KimiToolset()
    toolset.add(_SpyTool("read", "Read a file.", []), source="builtin")
    assert toolset.find("tool_search") is None
    # 0 extra tokens: nothing mentions second-class tools at all.
    assert not any(
        "second-class" in tool.base.description for tool in toolset.all_registered_tools()
    )


    def test_tool_search_description_caps_long_lists() -> None:
        names = [f"tool_{index:02d}" for index in range(25)]
        description = build_tool_search_description(names)
        for name in names[:20]:
            assert f"`{name}`" in description
        for name in names[20:]:
            assert f"`{name}`" not in description
        assert "and 5 more" in description


def test_tool_search_description_includes_mcp_hint_only_when_needed() -> None:
    without = build_tool_search_description(["research"])
    assert "mcp_invoke" not in without
    with_hint = build_tool_search_description(["research"], include_mcp_hint=True)
    assert "mcp_invoke" in with_hint


def test_description_channel_survives_a_prompt_without_catalog() -> None:
    """The decisive regression test: `btw` sends tools with no catalog block.

    Mirrors ``btw.py``: ``prompt = agent.get_system_prompt()`` and
    ``tools = toolset.tools``.  The catalog is absent, yet the model must still be
    able to learn that `research` exists.
    """
    ws = _workspace()
    toolset = ws.toolset
    prompt = "You are a helpful assistant."
    tools = toolset.tools

    assert "<deferred-tools-catalog>" not in prompt
    search = next(tool for tool in tools if tool.name == "tool_search")
    assert "research" in search.description


def test_catalog_lists_builtin_brief_not_full_description(runtime: Any) -> None:
    ws = _workspace()
    toolset = ws.toolset
    _add_mcp_tools(toolset, runtime, 2)
    assert toolset.apply_extension_deferral(force=True) is True

    catalog = toolset.render_deferred_catalog(max_tokens=2_000)
    assert "`research`" in catalog
    assert "Research the workspace." in catalog
    assert "Deep research over the workspace." not in catalog
    # mcp/plugin names are still rendered: that list is what scales.
    assert "mcp__server__tool_0" in catalog


# ── the description must never reach the model before `tool_search` ─────────

_MARKER = "UNIQUE-SECOND-CLASS-DESCRIPTION-MARKER"


def _llm_surface(soul: Any, toolset: KimiToolset) -> str:
    """Everything one agent-loop step hands to the model, flattened to one string.

    That is: the **live system prompt** (including ``<deferred-tools-catalog>``),
    **every tool schema** sent with the request, the **PTC bridge listing**, the
    pending **prefix-freeze notices**, and the **rejection hint** a blocked call
    gets.  Nothing else is model-visible.
    """
    from kimi_cli.soul.prefix_freeze import PrefixFreezeWindow
    from kimi_cli.tools.py.ptc_runtime import format_ptc_tool_signatures

    window = PrefixFreezeWindow(enabled=True)
    window.get_frozen(soul._build_live_system_prompt(), toolset.sorted_tools)
    window.record_tool_mutation("tool_added", "a_dynamic_tool")

    rejection = toolset._second_class_rejection("research")
    return "\n".join(
        [
            soul._build_live_system_prompt(),
            orjson.dumps([tool.model_dump() for tool in toolset.sorted_tools]).decode(),
            format_ptc_tool_signatures(toolset),
            window.format_pending_notices() or "",
            rejection.message if rejection is not None else "",
        ]
    )


def _soul_with(toolset: KimiToolset, runtime: Any, tmp_path: Path) -> Any:
    from kimi_cli.soul.agent import Agent
    from kimi_cli.soul.context import Context
    from kimi_cli.soul.kimisoul import KimiSoul

    agent = Agent(
        name="Second class test agent",
        system_prompt="Base prompt.",
        toolset=toolset,
        runtime=runtime,
    )
    return KimiSoul(agent, context=Context(file_backend=tmp_path / "history.jsonl"))


async def test_second_class_brief_reaches_the_model_but_full_description_does_not(
    runtime: Any, tmp_path: Path
) -> None:
    """At session start only the brief summary reaches the model.

    The full description/schema stays behind ``tool_search``; the short
    ``brief_description`` is catalogued so the model knows the tool exists.
    """
    calls: list[str] = []
    toolset = KimiToolset()
    toolset.add(_SpyTool("read", "FIRST-CLASS-READ-DESCRIPTION", calls), source="builtin")
    toolset.add(_SecondClassSpyTool("research", _MARKER, calls), source="builtin")
    soul = _soul_with(toolset, runtime, tmp_path)

    surface = _llm_surface(soul, toolset)
    # Non-vacuity: the scan really does see tool descriptions (the first-class
    # tool's one is right there) — only the second-class full description is missing.
    assert "FIRST-CLASS-READ-DESCRIPTION" in surface
    assert _MARKER not in surface
    # The catalog names the tool and carries only its brief summary.
    assert "<deferred-tools-catalog>" in surface
    assert "`research`" in surface
    assert "Research the workspace." in surface
    # The name also appears in the tool_search description, which makes the tool
    # discoverable even in hosts that render no catalog block.
    assert "`research`" in _search_tool(toolset).base.description

    # ... and the description appears exactly where it is allowed to: in the
    # search result that reveals the tool.
    result = await _handle(toolset, _call("tool_search", {"exact_name": "research"}))
    assert result.return_value.is_error is False
    assert _MARKER in result.return_value.output

    # After the search the tool is callable; nothing else changed.
    executed = await _handle(toolset, _call("research", {"text": "hi"}, "tc-2"))
    assert executed.return_value.is_error is False
    assert calls == ["research"]

    # Activation opens the call gate only: the schema is never promoted back into
    # the tool list (it lives in the conversation, from the search result).
    assert "research" not in {tool.name for tool in toolset.sorted_tools}
    assert _MARKER not in surface
    assert _MARKER not in orjson.dumps(
        [tool.model_dump() for tool in toolset.sorted_tools]
    ).decode()


async def test_mcp_host_never_publishes_second_class_tools(runtime: Any) -> None:
    """The MCP host is another model-facing surface: no names, no descriptions."""
    from kimi_cli.mcp.server import MCPKimixServer

    calls: list[str] = []
    toolset = KimiToolset()
    toolset.add(_SpyTool("read", "Read a file.", calls), source="builtin")
    toolset.add(_SecondClassSpyTool("research", _MARKER, calls), source="builtin")

    server = MCPKimixServer(
        runtime,
        agent=SimpleNamespace(toolset=toolset, system_prompt="Base prompt."),
        name="second-class-test",
        include_resources=False,
        include_prompts=False,
    )
    tools = await server.server.list_tools()
    assert "read" in {tool.name for tool in tools}
    assert "research" not in {tool.name for tool in tools}
    assert all(_MARKER not in (tool.description or "") for tool in tools)


def test_ptc_bridge_never_advertises_second_class_tools() -> None:
    """The Python PTC bridge advertises only what is actually callable."""
    from kimi_cli.tools.py.ptc_bridge import PTCBridgeServer
    from kimi_cli.tools.py.ptc_runtime import format_ptc_tool_signatures

    ws = _workspace()
    toolset = ws.toolset
    toolset.add(_SecondClassSpyTool("recall", _MARKER, ws.calls), source="builtin")

    bridge = PTCBridgeServer(toolset)
    assert "read" in bridge._allowed_tool_names()
    assert "research" not in bridge._allowed_tool_names()
    assert "recall" not in bridge._allowed_tool_names()
    signatures = format_ptc_tool_signatures(toolset)
    assert _MARKER not in signatures
    assert "research" not in signatures


def test_description_refresh_updates_base_schema() -> None:
    ws = _workspace()
    toolset = ws.toolset
    search = _search_tool(toolset)
    assert "recall" not in search.base.description
    version = toolset._tool_search_version

    toolset.add(_SecondClassSpyTool("recall", "Search history.", ws.calls), source="builtin")

    assert "recall" in search.base.description
    assert toolset._tool_search_version > version
    entry = toolset.get_tool_search_index().get_exact("recall")
    assert entry is not None and entry.second_class is True


def test_second_class_flag_ignores_extension_thresholds() -> None:
    """Second-class withholding must not depend on `tool_search_deferral_*`."""
    ws = _workspace()
    assert ws.toolset.apply_extension_deferral(enabled=False) is False
    assert "research" not in _tool_names(ws.toolset.tools)
    assert "tool_search" in _tool_names(ws.toolset.tools)
    assert ws.toolset.render_deferred_catalog() != ""


# ── Phase 2: the eight builtin declarations ─────────────────────────────────


@pytest.mark.parametrize(
    ("module_name", "class_name", "tool_name"),
    [
        ("kimi_cli.tools.subagent", "AgentList", "list_agents"),
        ("kimi_cli.tools.broadcast", "Broadcast", "broadcast"),
        ("kimi_cli.tools.swarm", "AgentSwarm", "workflow"),
        ("kimi_cli.tools.computer_use", "ComputerUse", "computer_use"),
        ("kimi_cli.tools.browser_use", "BrowserUse", "browser_use"),
        ("kimi_cli.tools.recall", "RecallTool", "recall"),
        ("kimi_cli.tools.recall", "MemoryTool", "memory"),
        ("kimi_cli.tools.research", "Research", "research"),
    ],
)
def test_all_eight_builtin_tools_are_second_class(
    module_name: str, class_name: str, tool_name: str
) -> None:
    import importlib

    tool_cls = getattr(importlib.import_module(module_name), class_name)
    assert tool_cls.first_class is False
    assert tool_cls.name == tool_name


def test_workflow_loads_for_any_non_subagent_session(runtime: Any) -> None:
    from kimi_cli.tools import SkipThisTool
    from kimi_cli.tools.swarm import AgentSwarm

    session = SimpleNamespace(custom_data={}, custom_config={})
    tool = AgentSwarm(session)
    assert tool.name == "workflow"
    assert tool.first_class is False
    assert tool.is_first_class is False

    disabled = SimpleNamespace(
        custom_data={},
        custom_config={"config_json": {"subagent": False}},
    )
    with pytest.raises(SkipThisTool):
        AgentSwarm(disabled)


def test_platform_specific_tools_keep_the_flag_when_they_load() -> None:
    """`computer_use` skips on non-Windows; the flag applies when it does load."""
    from kimi_cli.tools.computer_use import ComputerUse

    assert ComputerUse.first_class is False
    assert os.name in {"nt", "posix"}
