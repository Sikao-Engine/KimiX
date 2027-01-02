"""Tests for agent loading functionality."""

from __future__ import annotations

import tempfile
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from inline_snapshot import snapshot

from kimi_cli.config import Config
from kimi_cli.exception import InvalidToolError, SystemPromptTemplateError
from kimi_cli.session import Session
from kimi_cli.soul.agent import BuiltinSystemPromptArgs, Runtime, _load_system_prompt, load_agent
from kimi_cli.soul.approval import Approval
from kimi_cli.soul.denwarenji import DenwaRenji
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.utils.environment import Environment


def test_load_system_prompt(system_prompt_file: Path, builtin_args: BuiltinSystemPromptArgs):
    """Test loading system prompt with template substitution."""
    prompt = _load_system_prompt(system_prompt_file, {"CUSTOM_ARG": "test_value"}, builtin_args)

    assert "Test system prompt with " in prompt
    assert builtin_args.KIMI_OS in prompt  # Should contain the OS kind
    assert "test_value" in prompt


def test_system_prompt_contains_platform_info(builtin_args: BuiltinSystemPromptArgs):
    """System prompt should contain OS information (issue #1649).

    On Windows, the model needs to know it's on Windows so it doesn't
    generate Linux commands. The platform info must be in the system prompt,
    not just in tool descriptions.
    """
    from kimi_cli.agentspec import DEFAULT_AGENT_FILE

    prompt = _load_system_prompt(
        DEFAULT_AGENT_FILE.parent / "system.md",
        {"ROLE_ADDITIONAL": ""},
        builtin_args,
    )

    # System prompt must include OS kind
    assert builtin_args.KIMI_OS in prompt


_WINDOWS_PWSH_HINT = "Default shell tool: `pwsh` (use PowerShell syntax"
_WINDOWS_BASH_SYNTAX_HINT = "When using `bash` (Git Bash), use POSIX syntax"
_NON_WINDOWS_BASH_HINT = "Default shell tool: `bash`."


@pytest.mark.parametrize(
    "os_kind",
    ["Windows", "macOS", "Linux"],
    ids=["windows", "macos", "linux"],
)
def test_system_prompt_renders_os(temp_work_dir, os_kind):
    """Surface OS name and the platform default shell on every platform.

    On Windows the OS note names ``pwsh`` as the default shell tool with
    PowerShell syntax (``$null`` / ``Out-Null``) and scopes POSIX syntax to
    ``bash`` (Git Bash); non-Windows platforms name ``bash``.
    """
    from kimi_cli.agentspec import DEFAULT_AGENT_FILE

    args = BuiltinSystemPromptArgs(
        KIMI_WORK_DIR=temp_work_dir,
        KIMI_SKILLS="No skills found.",
        KIMI_OS=os_kind,
    )
    assert args.KIMI_SHELL == ("pwsh" if os_kind == "Windows" else "bash")
    prompt = _load_system_prompt(
        DEFAULT_AGENT_FILE.parent / "system.md",
        {"ROLE_ADDITIONAL": ""},
        args,
    )

    assert os_kind in prompt
    if os_kind == "Windows":
        assert _WINDOWS_PWSH_HINT in prompt
        assert _WINDOWS_BASH_SYNTAX_HINT in prompt
        assert "Use Unix shell syntax inside Shell commands" not in prompt
    else:
        assert _NON_WINDOWS_BASH_HINT in prompt
        assert _WINDOWS_PWSH_HINT not in prompt


def test_resolve_platform_shell_name() -> None:
    from kimi_cli.utils.environment import resolve_platform_shell_name

    assert resolve_platform_shell_name("Windows") == "pwsh"
    assert resolve_platform_shell_name("Linux") == "bash"
    assert resolve_platform_shell_name("macOS") == "bash"
    assert resolve_platform_shell_name("Windows", "bash") == "bash"
    assert resolve_platform_shell_name("Windows", "powershell") == "pwsh"
    assert resolve_platform_shell_name("Windows", "pwsh") == "pwsh"
    assert resolve_platform_shell_name("Linux", "powershell") == "pwsh"
    assert resolve_platform_shell_name("Linux", "pwsh") == "pwsh"
    assert resolve_platform_shell_name("Windows", "unknown") == "pwsh"


def test_configured_agent_shell_name_reads_default_manifest(tmp_path, monkeypatch) -> None:
    import kimix.base

    from kimi_cli.utils.environment import configured_agent_shell_name

    manifest = tmp_path / "agent.json"
    monkeypatch.setattr(kimix.base, "_default_agent_file", manifest)

    manifest.write_text('{"agent": {"shell": "bash"}}', encoding="utf-8")
    assert configured_agent_shell_name() == "bash"
    manifest.write_text('{"agent": {"shell": "Powershell"}}', encoding="utf-8")
    assert configured_agent_shell_name() == "powershell"
    manifest.write_text('{"agent": {"shell": "pwsh"}}', encoding="utf-8")
    assert configured_agent_shell_name() == "pwsh"
    manifest.write_text('{"agent": {"shell": "unknown"}}', encoding="utf-8")
    assert configured_agent_shell_name() is None
    manifest.write_text('{"agent": {}}', encoding="utf-8")
    assert configured_agent_shell_name() is None
    manifest.write_text("not json", encoding="utf-8")
    assert configured_agent_shell_name() is None


def test_builtin_args_derive_kimi_shell(temp_work_dir) -> None:
    win = BuiltinSystemPromptArgs(
        KIMI_WORK_DIR=temp_work_dir, KIMI_SKILLS="", KIMI_OS="Windows"
    )
    assert win.KIMI_SHELL == "pwsh"
    linux = BuiltinSystemPromptArgs(
        KIMI_WORK_DIR=temp_work_dir, KIMI_SKILLS="", KIMI_OS="Linux"
    )
    assert linux.KIMI_SHELL == "bash"
    explicit = BuiltinSystemPromptArgs(
        KIMI_WORK_DIR=temp_work_dir,
        KIMI_SKILLS="",
        KIMI_OS="Windows",
        KIMI_SHELL="bash",
    )
    assert explicit.KIMI_SHELL == "bash"


def test_load_system_prompt_renders_spec_arg_templates(temp_work_dir) -> None:
    """Template syntax inside spec args (e.g. ROLE_ADDITIONAL) is rendered
    against the builtin args before the outer render."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        system_md = tmpdir / "system.md"
        system_md.write_text("${ROLE_ADDITIONAL}", encoding="utf-8")
        args = BuiltinSystemPromptArgs(
            KIMI_WORK_DIR=temp_work_dir,
            KIMI_SKILLS="No skills found.",
            KIMI_OS="Windows",
        )
        prompt = _load_system_prompt(
            system_md,
            {"ROLE_ADDITIONAL": "Use ${KIMI_SHELL} on ${KIMI_OS}. Plain $ stays."},
            args,
        )
    assert prompt == "Use pwsh on Windows. Plain $ stays."


def test_explore_prompt_renders_platform_shell(temp_work_dir) -> None:
    from kimi_cli.agentspec import DEFAULT_AGENT_FILE, load_agent_spec

    spec = load_agent_spec(DEFAULT_AGENT_FILE.parent / "explore.yaml")
    for os_kind, shell in (("Windows", "pwsh"), ("Linux", "bash"), ("macOS", "bash")):
        args = BuiltinSystemPromptArgs(
            KIMI_WORK_DIR=temp_work_dir,
            KIMI_SKILLS="No skills found.",
            KIMI_OS=os_kind,
        )
        prompt = _load_system_prompt(spec.system_prompt_path, spec.system_prompt_args, args)
        assert f"Use {shell} ONLY for read-only operations" in prompt
        assert "Use Shell ONLY" not in prompt


def test_load_system_prompt_allows_literal_dollar(builtin_args: BuiltinSystemPromptArgs):
    """System prompt should allow literal $ without template errors."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        system_md = tmpdir / "system.md"
        system_md.write_text("Price is $100, path $PATH, os ${KIMI_OS}.")
        prompt = _load_system_prompt(system_md, {}, builtin_args)

    assert "$100" in prompt
    assert "$PATH" in prompt
    assert builtin_args.KIMI_OS in prompt


def test_load_system_prompt_include(builtin_args: BuiltinSystemPromptArgs):
    """System prompt should support {% include "file.md" %} directives."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        included = tmpdir / "extra.md"
        included.write_text("Included content here")
        system_md = tmpdir / "system.md"
        system_md.write_text('Main prompt. {% include "extra.md" %} End.')
        prompt = _load_system_prompt(system_md, {}, builtin_args)

    assert "Main prompt." in prompt
    assert "Included content here" in prompt
    assert "End." in prompt


def test_load_system_prompt_missing_arg_raises(builtin_args: BuiltinSystemPromptArgs):
    """Missing template args should raise a dedicated error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        system_md = tmpdir / "system.md"
        system_md.write_text("Missing ${UNKNOWN_ARG}.")
        with pytest.raises(SystemPromptTemplateError):
            _load_system_prompt(system_md, {}, builtin_args)


def test_load_tools_valid(runtime: Runtime):
    """Test loading valid tools."""
    tool_paths = ["kimi_cli.tools.todo:TodoList", "kimi_cli.tools.web:SearchWeb"]
    toolset = KimiToolset()
    toolset.load_tools(
        tool_paths,
        {
            Runtime: runtime,
            Config: runtime.config,
            BuiltinSystemPromptArgs: runtime.builtin_args,
            Session: runtime.session,
            DenwaRenji: runtime.denwa_renji,
            Approval: runtime.approval,
            Environment: runtime.environment,
        },
    )
    assert len(toolset.tools) == snapshot(2)

def test_load_tools_invalid(runtime: Runtime):
    """Test loading with invalid tool paths."""
    tool_paths = ["kimi_cli.tools.nonexistent:Tool", "kimi_cli.tools.todo:TodoList"]
    toolset = KimiToolset()
    try:
        toolset.load_tools(
            tool_paths,
            {
                Runtime: runtime,
                Config: runtime.config,
                BuiltinSystemPromptArgs: runtime.builtin_args,
                Session: runtime.session,
                DenwaRenji: runtime.denwa_renji,
                Approval: runtime.approval,
                Environment: runtime.environment,
            },
        )
        raise AssertionError("should fail to load non-existing tool")
    except InvalidToolError as e:
        assert "kimi_cli.tools.nonexistent:Tool" in str(e)


def test_load_tools_by_tool_name_string(runtime: Runtime):
    """Agent manifests may list tools by their tool name string (e.g.
    ``kimi_cli.tools.file:read``) instead of the Python class name."""
    from kimi_cli.tools import RETIRED_TODO_TOOL_NAMES
    from kimi_cli.vfs import VFS
    tool_paths = [
        f"kimi_cli.tools.todo:{RETIRED_TODO_TOOL_NAMES[0]}",
        "kimi_cli.tools.web:web_search",
        "kimi_cli.tools.file:read",
    ]
    toolset = KimiToolset()
    toolset.load_tools(
        tool_paths,
        {
            Runtime: runtime,
            Config: runtime.config,
            BuiltinSystemPromptArgs: runtime.builtin_args,
            Session: runtime.session,
            DenwaRenji: runtime.denwa_renji,
            Approval: runtime.approval,
            Environment: runtime.environment,
            VFS: None,
        },
    )
    assert len(toolset.tools) == snapshot(3)
    for name in ("todo_list", "web_search", "read"):
        assert toolset.find(name) is not None, f"tool {name!r} was not registered"


def test_find_tool_class_by_name_resolves_tool_name_strings():
    """_find_tool_class_by_name maps a tool name string to its class."""
    import importlib

    from kimi_cli.soul.toolset import KimiToolset

    module = importlib.import_module("kimi_cli.tools.file")
    tool_cls = KimiToolset._find_tool_class_by_name(module, "read")
    assert tool_cls is not None
    assert tool_cls.__name__ == "ReadFile"
    assert tool_cls.name == "read"

    expected = {
        "read_image": "ReadMediaFile",
          "grep": "Grep",
        "edit": "EditFile",
        "write": "WriteFile",
    }
    for tool_name, class_name in expected.items():
        resolved = KimiToolset._find_tool_class_by_name(module, tool_name)
        assert resolved is not None, f"{tool_name!r} did not resolve"
        assert resolved.__name__ == class_name, f"{tool_name!r} resolved to {resolved.__name__}"

    web_module = importlib.import_module("kimi_cli.tools.web")
    search_web = KimiToolset._find_tool_class_by_name(web_module, "web_search")
    assert search_web is not None and search_web.__name__ == "SearchWeb"

    todo_module = importlib.import_module("kimi_cli.tools.todo")
    from kimi_cli.tools import RETIRED_TODO_TOOL_NAMES
    todo_list = KimiToolset._find_tool_class_by_name(
        todo_module, RETIRED_TODO_TOOL_NAMES[0]
    )
    assert todo_list is not None and todo_list.__name__ == "TodoList"


def test_resolve_tool_class_shared_helper():
    """resolve_tool_class resolves both class-name and tool-name manifest entries."""
    import importlib

    from kimi_cli.tools import resolve_tool_class

    file_module = importlib.import_module("kimi_cli.tools.file")
    # Class-name entry (Run-style) and tool-name entry (read-style).
    assert resolve_tool_class(file_module, "ReadFile") is not None
    read_cls = resolve_tool_class(file_module, "read")
    assert read_cls is not None and read_cls.__name__ == "ReadFile"
    edit_cls = resolve_tool_class(file_module, "edit")
    assert edit_cls is not None and edit_cls.__name__ == "EditFile"
    assert resolve_tool_class(file_module, "does_not_exist") is None


def test_shipped_agent_manifests_use_tool_name_strings():
    """Every entry in src/kimix/agent_*.json uses the tool name string and resolves."""
    import importlib
    import json

    from kimi_cli.soul.toolset import KimiToolset

    manifests_dir = Path(__file__).resolve().parents[3] / "src" / "kimix"
    manifests = sorted(manifests_dir.glob("agent_*.json"))
    assert manifests, f"no agent manifests under {manifests_dir}"
    checked = 0
    for manifest in manifests:
        tools = json.loads(manifest.read_text(encoding="utf-8"))["agent"]["tools"]
        for entry in tools:
            module_name, class_name = entry.rsplit(":", 1)
            module = importlib.import_module(module_name)
            tool_cls = getattr(module, class_name, None)
            if not isinstance(tool_cls, type):
                tool_cls = KimiToolset._find_tool_class_by_name(module, class_name)
            assert tool_cls is not None, f"{entry} did not resolve"
            # A manifest may name the class (Broadcast) or the tool name
            # (broadcast); both are valid as long as one of them matches the
            # resolved tool class.
            assert class_name in {tool_cls.__name__, tool_cls.name}, (
                f"{entry} resolves to {tool_cls.__name__} (name={tool_cls.name!r})"
            )
            checked += 1
    assert checked >= 21


async def test_load_agent_honors_disabled_tools(runtime: Runtime):
    """disabled_tools entries are filtered out alongside exclude_tools."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        (tmpdir / "system.md").write_text("Main agent prompt", encoding="utf-8")
        agent_yaml = tmpdir / "agent.yaml"
        agent_yaml.write_text(
            'version: 1\nagent:\n  name: "Main"\n'
            "  system_prompt_path: ./system.md\n"
            "  tools:\n"
            '    - "kimi_cli.tools.todo:todo_list"\n'
            '    - "kimi_cli.tools.file:ReadFile"\n'
            "  disabled_tools:\n"
            '    - "kimi_cli.tools.file:read"\n',
            encoding="utf-8",
        )

        agent = await load_agent(agent_yaml, runtime, mcp_configs=[])

    names = [tool.name for tool in agent.toolset.tools]
    assert "todo_list" in names
    assert "read" not in names


async def test_load_agent_invalid_tools(agent_file_invalid_tools: Path, runtime: Runtime):
    """Test loading agent with invalid tools raises ValueError."""
    with pytest.raises(ValueError, match="Invalid tools"):
        await load_agent(agent_file_invalid_tools, runtime, mcp_configs=[])


async def test_load_agent_attaches_toolset_for_system_prompt(runtime: Runtime):
    """runtime._kx_toolset is attached before any lazy system_prompt_func call."""
    from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

    inner_prompt_fn = get_system_prompt(
        yolo=True, work_dir=runtime.session.work_dir, agent_role=SystemPromptType.Worker
    )
    calls: list[Any] = []

    def custom_prompt(rt: Runtime, is_compacting: bool = False, compact_export_path=None) -> str:
        calls.append(rt)
        assert rt._kx_toolset is not None
        return inner_prompt_fn(rt, is_compacting, compact_export_path)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        (tmpdir / "system.md").write_text("Main agent prompt", encoding="utf-8")
        agent_yaml = tmpdir / "agent.yaml"
        agent_yaml.write_text(
            'version: 1\nagent:\n  name: "Main"\n'
            "  system_prompt_path: ./system.md\n"
            "  tools:\n"
            '    - "kimi_cli.tools.file:ReadFile"\n',
            encoding="utf-8",
        )

        agent = await load_agent(
            agent_yaml, runtime, mcp_configs=[], custom_system_prompt=custom_prompt
        )
        # Lazy: load_agent did not call system_prompt_func, but already attached toolset.
        assert calls == []
        assert runtime._kx_toolset is agent.toolset
        rendered = agent.get_system_prompt()
        assert len(calls) == 1
        # # Tool guidance is deduplicated to rule-level lines (no per-tool
        # schema restatements like ``read: pass file_path`` or ``bash takes command``).
        assert "# Tool guidance" in rendered
        assert "`read`: pass `file_path`" not in rendered
        assert "`bash` takes `command`" not in rendered  # bash not in this manifest


async def test_load_agent_registers_builtin_subagent_types(runtime: Runtime):
    """Agent loading should register builtin subagent types without instantiating them."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create system prompts
        (tmpdir / "system.md").write_text("Main agent prompt")
        (tmpdir / "sub_system.md").write_text("Sub agent prompt")

        # Create builtin subagent type YAML (no nested subagents, minimal tools)
        builtin_type_yaml = tmpdir / "child.yaml"
        builtin_type_yaml.write_text(
            'version: 1\nagent:\n  name: "Sub"\n'
            "  system_prompt_path: ./sub_system.md\n"
            '  tools: ["kimi_cli.tools.todo:TodoList"]\n'
        )

        # Create main agent YAML that registers one builtin subagent type
        agent_yaml = tmpdir / "agent.yaml"
        agent_yaml.write_text(
            'version: 1\nagent:\n  name: "Main"\n'
            "  system_prompt_path: ./system.md\n"
            '  tools: ["kimi_cli.tools.todo:TodoList"]\n'
            "  subagents:\n"
            "    coder:\n"
            "      path: ./child.yaml\n"
            '      description: "A sub agent"\n'
        )

        agent = await load_agent(agent_yaml, runtime, mcp_configs=[])

        builtin_type = agent.runtime.labor_market.require_builtin_type("coder")
        assert builtin_type.name == "coder"
        assert builtin_type.description == "A sub agent"
        assert builtin_type.agent_file.samefile(builtin_type_yaml)


async def test_load_agent_starts_mcp_in_background(runtime: Runtime, monkeypatch):
    called: dict[str, bool] = {}

    async def fake_load_mcp_tools(self, mcp_configs, runtime, in_background: bool = True):
        called["in_background"] = in_background

    monkeypatch.setattr(KimiToolset, "load_mcp_tools", fake_load_mcp_tools)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        (tmpdir / "system.md").write_text("Main agent prompt")
        agent_yaml = tmpdir / "agent.yaml"
        agent_yaml.write_text(
            'version: 1\nagent:\n  name: "Main"\n'
            "  system_prompt_path: ./system.md\n"
            '  tools: ["kimi_cli.tools.todo:TodoList"]\n'
        )

        await load_agent(agent_yaml, runtime, mcp_configs=[{"mcpServers": {}}])

    assert called == {"in_background": True}


async def test_load_agent_can_defer_mcp_loading(runtime: Runtime, monkeypatch):
    called: dict[str, bool] = {}

    async def fake_load_mcp_tools(self, mcp_configs, runtime, in_background: bool = True):
        called["load_called"] = True

    def fake_defer_mcp_tool_loading(self, mcp_configs, runtime):
        called["defer_called"] = True

    monkeypatch.setattr(KimiToolset, "load_mcp_tools", fake_load_mcp_tools)
    monkeypatch.setattr(KimiToolset, "defer_mcp_tool_loading", fake_defer_mcp_tool_loading)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        (tmpdir / "system.md").write_text("Main agent prompt")
        agent_yaml = tmpdir / "agent.yaml"
        agent_yaml.write_text(
            'version: 1\nagent:\n  name: "Main"\n'
            "  system_prompt_path: ./system.md\n"
            '  tools: ["kimi_cli.tools.todo:TodoList"]\n'
        )

        await load_agent(
            agent_yaml,
            runtime,
            mcp_configs=[{"mcpServers": {}}],
            start_mcp_loading=False,
        )

    assert called == {"defer_called": True}


@pytest.fixture
def agent_file_invalid_tools() -> Generator[Path, Any, Any]:
    """Create an agent configuration file with invalid tools."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # Create system.md
        system_md = tmpdir / "system.md"
        system_md.write_text("You are a test agent")

        # Create agent.yaml with invalid tools
        agent_yaml = tmpdir / "agent.yaml"
        agent_yaml.write_text("""
version: 1
agent:
  name: "Test Agent"
  system_prompt_path: ./system.md
  tools: ["kimi_cli.tools.nonexistent:Tool"]
""")

        yield agent_yaml


@pytest.fixture
def system_prompt_file() -> Generator[Path, Any, Any]:
    """Create a system prompt file with template variables."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        system_md = tmpdir / "system.md"
        system_md.write_text("Test system prompt with ${KIMI_OS} and ${CUSTOM_ARG}")

        yield system_md
