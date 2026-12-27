"""Worker manifest toolset budget + Windows single-primary-shell policy tests."""

from __future__ import annotations

import sys
from pathlib import Path

import orjson
import pytest

from kimi_cli.soul.agent import Runtime, load_agent

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER_MANIFEST = REPO_ROOT / "src" / "kimix" / "agent_worker.json"


@pytest.mark.asyncio
async def test_worker_initial_tool_schema_budget(runtime: Runtime) -> None:
    agent = await load_agent(WORKER_MANIFEST, runtime, mcp_configs=[])
    toolset = agent.toolset
    tools = toolset.sorted_tools
    names = {tool.name for tool in tools}
    demoted = {
        "skill",
        "compact",
        "fetch_url",
        # `workflow` is a second-class tool (discover via tool_search).
        "workflow",
        # kimix_defection.md K-4: cold tools deferred behind tool_search.
        "glob",
    }
    assert demoted.isdisjoint(names), f"second-class tools leaked: {demoted & names}"
    assert demoted <= set(toolset.second_class_tools)
    # Core coding tools stay first class.
    for core in (
        "read", "edit", "write", "grep", "bash", "tool_search",
        "job_output", "python", "subagent", "todo_list",
    ):
        assert core in names, f"missing first-class core tool: {core}"
    # job_output reads jobs started by first-class background shells, so it must
    # be callable without a prior tool_search. subagent delegation is likewise a
    # primary action and must be immediately callable.
    assert "job_output" not in toolset.second_class_tools
    assert "subagent" not in toolset.second_class_tools
    assert not toolset.is_second_class("subagent")
    assert not toolset.is_deferred("subagent")
    assert "todo_list" not in toolset.second_class_tools
    assert not toolset.is_second_class("todo_list")
    assert not toolset.is_deferred("todo_list")
    total_chars = len(orjson.dumps([tool.model_dump() for tool in tools]))
    # `job_output`, `python` (~2.8K extra schema chars) and `subagent` (~2.9K)
    # are deliberately first class. Slimmed first-class `todo_list` adds ~2.3K
    # chars: measured total is 15,586 chars (the 9 other tools were 13,293),
    # so the cap is 16_000.
    assert total_chars <= 16_000, f"initial tool schema too large: {total_chars} chars"
    if sys.platform == "win32" and "bash" in names:
        # Single-primary-shell: pwsh is discoverable but not in the initial list.
        assert "pwsh" not in names
        assert "pwsh" in toolset.second_class_tools


@pytest.mark.asyncio
async def test_windows_pwsh_fallback_first_class_when_no_bash(
    runtime: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows-only shell policy")
    import kimi_cli.tools.file.bash.bash_tool as bash_tool
    import kimi_cli.tools.file.bash.pwsh_tool as pwsh_tool

    monkeypatch.setattr(bash_tool, "find_bash", lambda: None)
    monkeypatch.setattr(bash_tool, "_should_enable_bash", lambda: False)
    monkeypatch.setattr(bash_tool, "_find_git_bash_windows", lambda: None)
    monkeypatch.setattr(pwsh_tool, "find_pwsh", lambda: r"C:\pwsh\pwsh.exe")
    agent = await load_agent(WORKER_MANIFEST, runtime, mcp_configs=[])
    names = {tool.name for tool in agent.toolset.sorted_tools}
    assert "pwsh" in names
    assert "pwsh" not in agent.toolset.second_class_tools


def test_build_tool_search_description_stays_concise() -> None:
    from kimi_cli.tools.tool_search import build_tool_search_description

    desc = build_tool_search_description(
        [
            "skill",
            "compact",
            "fetch_url",
            "web_search",
            "subagent",
            "todo_list",
            "pwsh",
            "glob",
        ]
    )
    assert len(desc) < 700
    assert "skill" in desc and "pwsh" in desc
    # Deferred core tools must still be discoverable by name.
    assert "`glob`" in desc


def test_subagent_declares_first_class_and_worker_manifest_keeps_it() -> None:
    from types import SimpleNamespace

    from kimi_cli.agentspec import load_agent_spec
    from kimi_cli.tools.subagent import Agent

    assert Agent.first_class is True
    tool = Agent(SimpleNamespace(custom_config={}, custom_data={}))
    assert tool.is_first_class is True
    spec = load_agent_spec(WORKER_MANIFEST)
    assert "subagent" not in spec.second_class_tools


def test_todo_list_declares_first_class_and_worker_manifest_keeps_it() -> None:
    from types import SimpleNamespace

    from kimi_cli.agentspec import load_agent_spec
    from kimi_cli.tools.todo import TodoList

    assert TodoList.first_class is True
    assert TodoList(SimpleNamespace()).is_first_class is True
    assert "todo_list" not in load_agent_spec(WORKER_MANIFEST).second_class_tools
