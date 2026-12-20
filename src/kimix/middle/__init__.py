"""Kimix middle-end package.

A standalone OpenAI Chat Completions relay that sits between a frontend agent
and N OpenAI-compatible upstream providers.  Only lightweight, import-safe
exports live here; heavy FastAPI/uvicorn modules are imported lazily by
``kimix.middle.serve``.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
