"""Mode executors for the multi-mode edit tool."""

from __future__ import annotations

from typing import TYPE_CHECKING

lazy from kimi_cli.tools.file.edit.params import EditMode

from .replace import ReplaceModeExecutor
from .sloppy import SloppyModeExecutor

MODE_REGISTRY: dict[EditMode, type] = {
    "replace": ReplaceModeExecutor,
    "sloppy": SloppyModeExecutor,
}
