from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import orjson
import yaml
from pydantic import BaseModel, Field

from kimi_cli.exception import AgentSpecError

DEFAULT_AGENT_SPEC_VERSION = "1"
SUPPORTED_AGENT_SPEC_VERSIONS = (DEFAULT_AGENT_SPEC_VERSION,)


def get_agents_dir() -> Path:
    return Path(__file__).parent / "agents"


DEFAULT_AGENT_FILE = get_agents_dir() / "default" / "agent.yaml"
OKABE_AGENT_FILE = get_agents_dir() / "okabe" / "agent.yaml"


class Inherit(NamedTuple):
    """Marker class for inheritance in agent spec."""


inherit = Inherit()


class AgentSpec(BaseModel):
    """Agent specification."""

    extend: str | None = Field(default=None, description="Agent file to extend")
    name: str | Inherit = Field(default=inherit, description="Agent name")  # required
    system_prompt_path: Path | Inherit = Field(
        default=inherit, description="System prompt path"
    )  # required
    system_prompt_args: dict[str, str] = Field(
        default_factory=dict, description="System prompt arguments"
    )
    model: str | None = Field(default=None, description="Default model alias")
    when_to_use: str | None = Field(default=None, description="Usage guidance")
    tools: list[str] | None | Inherit = Field(default=inherit, description="Tools")  # required
    allowed_tools: list[str] | None | Inherit = Field(default=inherit, description="Allowed tools")
    exclude_tools: list[str] | None | Inherit = Field(
        default=inherit, description="Tools to exclude"
    )
    disabled_tools: list[str] | None | Inherit = Field(
        default=inherit, description="Tools to disable (excluded at load time)"
    )
    second_class_tools: list[str] | None | Inherit = Field(
        default=inherit,
        description="Loaded tools withheld from the initial tool list (second class)",
    )
    shell: str | None = Field(
        default=None, description="Preferred shell tool name ('bash' or 'powershell')"
    )
    subagents: dict[str, SubagentSpec] | None | Inherit = Field(
        default=inherit, description="Subagents"
    )


class SubagentSpec(BaseModel):
    """Subagent specification."""

    path: Path = Field(description="Subagent file path")
    description: str = Field(description="Subagent description")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedAgentSpec:
    """Resolved agent specification."""

    name: str
    system_prompt_path: Path
    system_prompt_args: dict[str, str]
    model: str | None
    when_to_use: str
    tools: list[str]
    allowed_tools: list[str] | None
    exclude_tools: list[str]
    disabled_tools: list[str]
    subagents: dict[str, SubagentSpec]
    second_class_tools: list[str] = ()  # type: ignore[assignment]
    shell: str | None = None


def load_agent_spec(agent_file: Path) -> ResolvedAgentSpec:
    """
    Load agent specification from file.

    Raises:
        FileNotFoundError: If the agent spec file is not found.
        AgentSpecError: If the agent spec is not valid.
    """
    agent_spec = _load_agent_spec(agent_file)
    assert agent_spec.extend is None, "agent extension should be recursively resolved"
    if isinstance(agent_spec.name, Inherit):
        raise AgentSpecError("Agent name is required")
    if isinstance(agent_spec.system_prompt_path, Inherit):
        raise AgentSpecError("System prompt path is required")
    if isinstance(agent_spec.tools, Inherit):
        raise AgentSpecError("Tools are required")
    if isinstance(agent_spec.allowed_tools, Inherit):
        agent_spec.allowed_tools = None
    if isinstance(agent_spec.exclude_tools, Inherit):
        agent_spec.exclude_tools = []
    if isinstance(agent_spec.disabled_tools, Inherit):
        agent_spec.disabled_tools = []
    if isinstance(agent_spec.second_class_tools, Inherit):
        agent_spec.second_class_tools = []
    if isinstance(agent_spec.subagents, Inherit):
        agent_spec.subagents = {}
    return ResolvedAgentSpec(
        name=agent_spec.name,
        system_prompt_path=agent_spec.system_prompt_path,
        system_prompt_args=agent_spec.system_prompt_args,
        model=agent_spec.model,
        when_to_use=agent_spec.when_to_use or "",
        tools=agent_spec.tools or [],
        allowed_tools=agent_spec.allowed_tools,
        exclude_tools=agent_spec.exclude_tools or [],
        disabled_tools=agent_spec.disabled_tools or [],
        subagents=agent_spec.subagents or {},
        second_class_tools=list(agent_spec.second_class_tools or []),
        shell=agent_spec.shell,
    )


def _load_agent_spec(agent_file: Path) -> AgentSpec:
    if not agent_file.exists():
        raise AgentSpecError(f"Agent spec file not found: {agent_file}")
    if not agent_file.is_file():
        raise AgentSpecError(f"Agent spec path is not a file: {agent_file}")
    suffix = agent_file.suffix.lower()
    try:
        with open(agent_file, encoding="utf-8") as f:
            if suffix == ".json":
                data: dict[str, Any] = orjson.loads(f.read())
            else:
                data: dict[str, Any] = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise AgentSpecError(f"Invalid YAML in agent spec file: {e}") from e
    except orjson.JSONDecodeError as e:
        raise AgentSpecError(f"Invalid JSON in agent spec file: {e}") from e

    version = str(data.get("version", DEFAULT_AGENT_SPEC_VERSION))
    if version not in SUPPORTED_AGENT_SPEC_VERSIONS:
        raise AgentSpecError(f"Unsupported agent spec version: {version}")

    agent_spec = AgentSpec(**data.get("agent", {}))
    if isinstance(agent_spec.system_prompt_path, Path):
        agent_spec.system_prompt_path = (
            agent_file.parent / agent_spec.system_prompt_path
        ).absolute()
    if isinstance(agent_spec.subagents, dict):
        for v in agent_spec.subagents.values():
            v.path = (agent_file.parent / v.path).absolute()
    if agent_spec.extend:
        if agent_spec.extend == "default":
            base_agent_file = DEFAULT_AGENT_FILE
        else:
            base_agent_file = (agent_file.parent / agent_spec.extend).absolute()
        base_agent_spec = _load_agent_spec(base_agent_file)
        if not isinstance(agent_spec.name, Inherit):
            base_agent_spec.name = agent_spec.name
        if not isinstance(agent_spec.system_prompt_path, Inherit):
            base_agent_spec.system_prompt_path = agent_spec.system_prompt_path
        for k, v in agent_spec.system_prompt_args.items():
            # system prompt args should be merged instead of overwritten
            base_agent_spec.system_prompt_args[k] = v
        if agent_spec.model is not None:
            base_agent_spec.model = agent_spec.model
        if agent_spec.when_to_use is not None:
            base_agent_spec.when_to_use = agent_spec.when_to_use
        if not isinstance(agent_spec.tools, Inherit):
            base_agent_spec.tools = agent_spec.tools
        if not isinstance(agent_spec.allowed_tools, Inherit):
            base_agent_spec.allowed_tools = agent_spec.allowed_tools
        if not isinstance(agent_spec.exclude_tools, Inherit):
            base_agent_spec.exclude_tools = agent_spec.exclude_tools
        if not isinstance(agent_spec.disabled_tools, Inherit):
            # Disabled tools are additive across extension: a child manifest
            # can disable more tools without re-listing the parent's list.
            base_disabled = base_agent_spec.disabled_tools
            merged_disabled: list[str] = (
                [] if isinstance(base_disabled, Inherit) or base_disabled is None
                else list(base_disabled)
            )
            if agent_spec.disabled_tools is not None:
                for entry in agent_spec.disabled_tools:
                    if entry not in merged_disabled:
                        merged_disabled.append(entry)
            base_agent_spec.disabled_tools = merged_disabled
        if not isinstance(agent_spec.subagents, Inherit):
            base_agent_spec.subagents = agent_spec.subagents
        if not isinstance(agent_spec.second_class_tools, Inherit):
            base_sc = base_agent_spec.second_class_tools
            merged_sc: list[str] = (
                [] if isinstance(base_sc, Inherit) or base_sc is None else list(base_sc)
            )
            if agent_spec.second_class_tools is not None:
                for entry in agent_spec.second_class_tools:
                    if entry not in merged_sc:
                        merged_sc.append(entry)
            base_agent_spec.second_class_tools = merged_sc
        if agent_spec.shell is not None:
            base_agent_spec.shell = agent_spec.shell
        agent_spec = base_agent_spec
    return agent_spec
