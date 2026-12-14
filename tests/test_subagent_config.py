from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

import kimix.cli_impl.commands as commands
from kimi_cli.config import Config, load_config_from_string
from kimi_cli.tools import SkipThisTool
from kimi_cli.tools.subagent import (
    Agent,
    AgentClose,
    AgentList,
    _parent_show_thinking_stream,
)


_SUBAGENT_TOOL_TYPES = (Agent, AgentList, AgentClose)


def _tool_session(config_json: dict[str, Any]) -> SimpleNamespace:
    return SimpleNamespace(
        custom_config={"config_json": config_json},
        custom_data={},
    )


def test_subagent_config_defaults_to_enabled() -> None:
    assert Config().subagent is True


def test_subagent_config_loads_from_json() -> None:
    assert load_config_from_string('{"subagent": false}').subagent is False


@pytest.mark.parametrize("tool_type", _SUBAGENT_TOOL_TYPES)
def test_subagent_tools_skip_when_json_config_disables_them(tool_type: type) -> None:
    session = _tool_session({"subagent": False})

    with pytest.raises(SkipThisTool):
        tool_type(session)


@pytest.mark.parametrize("tool_type", _SUBAGENT_TOOL_TYPES)
def test_subagent_tools_skip_when_typed_config_disables_them(tool_type: type) -> None:
    session = _tool_session({})

    with pytest.raises(SkipThisTool):
        tool_type(session, Config(subagent=False))


@pytest.mark.parametrize("tool_type", _SUBAGENT_TOOL_TYPES)
def test_subagent_tools_remain_enabled_by_default(tool_type: type) -> None:
    tool = tool_type(_tool_session({}))

    assert tool._session is not None


def test_workspace_json_overrides_typed_subagent_default() -> None:
    tool = Agent(_tool_session({"subagent": True}), Config(subagent=False))

    assert tool._session is not None


# ---------------------------------------------------------------------------
# Reasoning-display inheritance (``show_thinking_stream``)
# ---------------------------------------------------------------------------


def test_parent_show_thinking_stream_reads_typed_config() -> None:
    """A sub-agent follows the main agent's ``Config`` display preference."""
    assert (
        _parent_show_thinking_stream(_tool_session({}), Config(show_thinking_stream=True))
        is True
    )
    assert (
        _parent_show_thinking_stream(_tool_session({}), Config(show_thinking_stream=False))
        is False
    )


def test_parent_show_thinking_stream_workspace_json_overrides_typed_config() -> None:
    """The workspace JSON wins, exactly like the ``subagent`` toggle."""
    session = _tool_session({"show_thinking_stream": True})

    assert _parent_show_thinking_stream(session, Config(show_thinking_stream=False)) is True


def test_parent_show_thinking_stream_custom_config_override() -> None:
    session = SimpleNamespace(
        custom_config={"show_thinking_stream": False},
        custom_data={},
    )

    assert _parent_show_thinking_stream(session, Config(show_thinking_stream=True)) is False


def test_parent_show_thinking_stream_unknown_sources() -> None:
    """No parent value anywhere means "cannot tell", never a guess."""
    assert _parent_show_thinking_stream(_tool_session({}), None) is None
    assert _parent_show_thinking_stream(SimpleNamespace(), None) is None
    # Non-bool values (mock sessions) are ignored instead of trusted.
    session = _tool_session({"show_thinking_stream": "yes"})
    fake_config = SimpleNamespace(show_thinking_stream="no")
    assert _parent_show_thinking_stream(session, fake_config) is None  # type: ignore[arg-type]


def test_agent_remembers_the_parent_config() -> None:
    config = Config(show_thinking_stream=True)
    tool = Agent(_tool_session({}), config)

    assert tool._config is config


@pytest.mark.parametrize(
 ("enabled", "expected_names"),
 [
 (False, set()),
 # `list_agents` is second class: its schema is withheld from the initial tool
 # list and it is reachable through the auto-registered `tool_search` instead.
 (True, {"subagent", "interrupt_agent", "tool_search"}),
 ],
)
def test_tool_loader_applies_subagent_config(
 enabled: bool,
 expected_names: set[str],
) -> None:
 from kimi_cli.session import Session
 from kimi_cli.soul.toolset import KimiToolset

 toolset = KimiToolset()
 toolset.load_tools(
 [
 "kimi_cli.tools.subagent:subagent",
 "kimi_cli.tools.subagent:list_agents",
 "kimi_cli.tools.subagent:interrupt_agent",
 ],
 {
 Session: _tool_session({"subagent": enabled}),
 Config: Config(),
 },
 )
 assert {tool.name for tool in toolset.tools} == expected_names
 if enabled:
  assert toolset.is_second_class("list_agents")
  assert "list_agents" not in {tool.name for tool in toolset.tools}
  assert toolset.find("tool_search") is not None
 else:
  # `list_agents` never registered -> nothing is second class, so no
  # `tool_search` is auto-registered either.
  assert not toolset.is_second_class("list_agents")
  assert toolset.find("tool_search") is None


class _CommandSession:
    def __init__(self) -> None:
        self.custom_config: dict[str, Any] = {"config_json": {}}
        self.runtime_config = Config()
        self._cli = SimpleNamespace(
            soul=SimpleNamespace(
                agent=SimpleNamespace(
                    runtime=SimpleNamespace(config=self.runtime_config),
                ),
            ),
        )
        self._create_kwargs: dict[str, Any] = {"config": self.runtime_config}
        self.restart_count = 0

    def get_custom_config(self) -> dict[str, Any]:
        return self.custom_config

    async def _restart(self) -> None:
        self.restart_count += 1


def _run_command(session: _CommandSession, monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setattr(commands, "get_default_session", lambda: session)
    monkeypatch.setattr(commands, "run_on_event_loop", asyncio.run)
    result = commands._cmd_subagent(["subagent", value], [])
    assert result == (None, False)


@pytest.mark.parametrize(
    ("value", "enabled"),
    [("on", True), ("off", False)],
)
def test_subagent_command_updates_session_and_reloads_tools(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    enabled: bool,
) -> None:
    session = _CommandSession()

    _run_command(session, monkeypatch, value)

    assert session.custom_config["config_json"]["subagent"] is enabled
    assert session.runtime_config.subagent is enabled
    assert session._create_kwargs["config"] is session.runtime_config
    assert session.restart_count == 1


def test_subagent_command_rejects_invalid_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    session = _CommandSession()
    monkeypatch.setattr(commands, "get_default_session", lambda: session)

    result = commands._cmd_subagent(["subagent", "invalid"], [])

    assert result == (None, False)
    assert session.restart_count == 0


def test_subagent_command_requires_active_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(commands, "get_default_session", lambda: None)

    result = commands._cmd_subagent(["subagent", "off"], [])

    assert result == (None, False)


def test_subagent_command_registered() -> None:
    assert commands._command_map["subagent"] is commands._cmd_subagent