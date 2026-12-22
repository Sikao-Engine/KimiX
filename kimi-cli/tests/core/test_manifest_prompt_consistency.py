"""Manifest / prompt consistency gate (Phase 2 D4).

Ensures:
- every tool path in ``tools`` / ``allowed_tools`` / ``exclude_tools`` /
  ``disabled_tools`` of every agent manifest (YAML under
  ``kimi-cli/src/kimi_cli/agents/`` and JSON under ``src/kimix/``) resolves to a
  real tool class;
- rendered system prompts contain zero literal backticked ``Shell`` /
  ``TaskList`` / ``TaskStop`` tool references on Windows, Linux, and macOS;
- the default agent and coder subagent actually load at least one shell tool
  (``bash`` or ``pwsh``) and ``python``.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import orjson
import pytest
import yaml

from kimi_cli.agentspec import DEFAULT_AGENT_FILE, get_agents_dir, load_agent_spec
from kimi_cli.soul.agent import (
    BuiltinSystemPromptArgs,
    Runtime,
    _load_system_prompt,
    load_agent,
)
from kimi_cli.tools import resolve_tool_class
from kimi_cli.utils.environment import resolve_platform_shell_name

REPO_ROOT = Path(__file__).resolve().parents[3]
KIMIX_MANIFESTS_DIR = REPO_ROOT / "src" / "kimix"

_MANIFEST_KEYS = ("tools", "allowed_tools", "exclude_tools", "disabled_tools")
_FORBIDDEN_TOOL_NAMES = ("Shell", "TaskList", "TaskStop")


def _iter_manifest_paths() -> Iterator[tuple[Path, Literal["yaml", "json"]]]:
    for yaml_path in sorted(get_agents_dir().rglob("*.yaml")):
        yield yaml_path, "yaml"
    for json_path in sorted(KIMIX_MANIFESTS_DIR.glob("*.json")):
        try:
            data = orjson.loads(json_path.read_bytes())
        except orjson.JSONDecodeError:
            continue
        # src/kimix also holds non-agent config files (e.g. default_config.json).
        if isinstance(data, dict) and isinstance(data.get("agent"), dict):
            yield json_path, "json"


def _raw_agent_dict(path: Path, kind: Literal["yaml", "json"]) -> dict[str, Any]:
    if kind == "json":
        data = orjson.loads(path.read_bytes())
    else:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path}: top-level manifest must be a mapping"
    agent = data.get("agent")
    assert isinstance(agent, dict), f"{path}: manifest has no 'agent' mapping"
    return agent


def _iter_tool_entries() -> Iterator[tuple[Path, str, str]]:
    for path, kind in _iter_manifest_paths():
        agent = _raw_agent_dict(path, kind)
        for key in _MANIFEST_KEYS:
            entries = agent.get(key)
            if not entries:
                continue
            for entry in entries:
                yield path, key, str(entry)


def test_manifest_files_present() -> None:
    paths = list(_iter_manifest_paths())
    kinds = [kind for _, kind in paths]
    assert kinds.count("yaml") >= 4, "expected the shipped YAML agent specs"
    assert kinds.count("json") >= 6, "expected all src/kimix/agent_*.json manifests"


def test_every_manifest_tool_path_resolves() -> None:
    """No manifest may reference a dead module, stale class name, or bogus tool."""
    entries = list(_iter_tool_entries())
    assert entries, "no manifest tool entries found"
    failures: list[str] = []
    for path, key, entry in entries:
        module_name, sep, attr = entry.rpartition(":")
        if not sep or not module_name or not attr:
            failures.append(f"{path}: {key} entry {entry!r} is not module:attr")
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 — report every failure together
            failures.append(f"{path}: {key} entry {entry!r} import failed: {exc}")
            continue
        if resolve_tool_class(module, attr) is None:
            failures.append(
                f"{path}: {key} entry {entry!r} did not resolve to a tool class"
            )
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("os_kind", ["Windows", "Linux", "macOS"])
def test_rendered_prompts_have_no_stale_shell_tool_names(
    os_kind: str, temp_work_dir
) -> None:
    """Rendered system.md must never mention the retired generic Shell names."""
    args = BuiltinSystemPromptArgs(
        KIMI_WORK_DIR=temp_work_dir,
        KIMI_SKILLS="No skills found.",
        KIMI_OS=os_kind,
    )
    assert args.KIMI_SHELL == resolve_platform_shell_name(os_kind)
    assert args.KIMI_SHELL in {"bash", "pwsh"}

    for yaml_path in sorted(get_agents_dir().rglob("*.yaml")):
        spec = load_agent_spec(yaml_path)
        prompt = _load_system_prompt(
            spec.system_prompt_path, spec.system_prompt_args, args
        )
        assert prompt, f"{yaml_path}: rendered prompt is empty"
        for stale in _FORBIDDEN_TOOL_NAMES:
            assert f"`{stale}`" not in prompt, (
                f"{yaml_path}: rendered prompt still contains `{stale}` on {os_kind}"
            )
        # The platform shell tool name must actually be rendered in the prompt.
        assert args.KIMI_SHELL in prompt, (
            f"{yaml_path}: prompt does not mention platform shell {args.KIMI_SHELL} "
            f"on {os_kind}"
        )


async def test_default_agent_and_coder_load_shell_and_python(runtime: Runtime) -> None:
    """The default agent and coder manifest must expose a shell tool and python."""
    default_agent = await load_agent(DEFAULT_AGENT_FILE, runtime, mcp_configs=[])
    default_names = {tool.name for tool in default_agent.toolset.tools}
    assert default_names & {"bash", "pwsh"}, (
        f"default agent loaded no shell tool: {sorted(default_names)}"
    )
    assert "python" in default_names, (
        f"default agent loaded no python tool: {sorted(default_names)}"
    )

    coder_agent = await load_agent(
        DEFAULT_AGENT_FILE.parent / "coder.yaml", runtime, mcp_configs=[]
    )
    coder_names = {tool.name for tool in coder_agent.toolset.tools}
    assert coder_names & {"bash", "pwsh"}, (
        f"coder subagent loaded no shell tool: {sorted(coder_names)}"
    )
    assert "python" in coder_names, (
        f"coder subagent loaded no python tool: {sorted(coder_names)}"
    )
