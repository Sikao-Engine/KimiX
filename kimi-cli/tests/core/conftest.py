"""Turn-scoped fixtures shared by the agent loop tests."""

from collections.abc import Iterator

import pytest

from kimi_cli.config import cli_goal_mode


@pytest.fixture
def goal_mode() -> Iterator[None]:
    with cli_goal_mode.set(True):
        yield
