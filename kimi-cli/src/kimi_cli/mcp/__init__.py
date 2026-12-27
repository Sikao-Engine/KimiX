from __future__ import annotations

# PEP 810 lazy imports defer loading the heavy ``fastmcp``/``mcp`` dependency
# trees until an exported attribute is first accessed, so importing
# ``kimi_cli.mcp`` or a single submodule stays lightweight.
lazy from kimi_cli.mcp.client import MCPClient
lazy from kimi_cli.mcp.config import (
    discover_mcp_configs,
    load_global_mcp_config,
    load_project_mcp_config,
    merge_mcp_configs,
)
lazy from kimi_cli.mcp.prompts import MCPPromptManager
lazy from kimi_cli.mcp.resources import MCPResourceManager
lazy from kimi_cli.mcp.roots import MCPRootsHandler
lazy from kimi_cli.mcp.sampling import MCPSamplingHandler
lazy from kimi_cli.mcp.server import MCPKimixServer, serve_http, serve_stdio
lazy from kimi_cli.mcp.types import MCPConnectionInfo

__all__ = [
    "MCPClient",
    "MCPConnectionInfo",
    "MCPKimixServer",
    "MCPPromptManager",
    "MCPResourceManager",
    "MCPRootsHandler",
    "MCPSamplingHandler",
    "discover_mcp_configs",
    "load_global_mcp_config",
    "load_project_mcp_config",
    "merge_mcp_configs",
    "serve_http",
    "serve_stdio",
]
