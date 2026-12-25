"""Regression tests: the special /swarm CLI command was removed."""
from __future__ import annotations

from kimix.cli_impl import commands
from kimix.cli_impl import constants


def test_swarm_command_is_not_registered() -> None:
    assert "swarm" not in commands._command_map
    assert "swarm" not in commands._command_map_keys
    assert "swarm" not in commands._MULTILINE_COMMANDS
    assert "swarm" not in commands._command_arg_types
    assert not hasattr(commands, "_cmd_swarm")
    assert "/swarm" not in constants.HELP_STR
