"""LSP intelligence package (Phase 3 §2.4).

* :mod:`kimi_cli.lsp.client` — async stdio JSON-RPC 2.0 LSP client manager with
  lazy per-language server discovery, bounded request timeouts, idle shutdown
  and failure isolation.
* :mod:`kimi_cli.lsp.fallback` — built-in zero-dependency intelligence engine
  backed by the APSW repo map + AST/regex parsers (definition, references,
  hover, diagnostics, call graph, workspace symbols).

The typical caller tries :class:`LspClientManager` first and falls back to
:class:`FallbackIntelligence` whenever the manager returns ``None``.
"""

from __future__ import annotations

from kimi_cli.lsp.client import (
    DEFAULT_IDLE_TIMEOUT,
    DEFAULT_REQUEST_TIMEOUT,
    LANGUAGE_IDS,
    SERVER_CANDIDATES,
    Diagnostic,
    LspClient,
    LspClientManager,
    LspError,
    LspHover,
    LspLocation,
    LspResponseError,
    LspTimeoutError,
    LspUnavailable,
    WorkspaceSymbol,
    cleanup_live_clients,
    detect_language,
    discover_server_commands,
    encode_lsp_message,
    path_to_uri,
    read_lsp_message,
    uri_to_path,
)
from kimi_cli.lsp.fallback import FallbackIntelligence, format_diagnostic

__all__ = [
    "DEFAULT_IDLE_TIMEOUT",
    "DEFAULT_REQUEST_TIMEOUT",
    "LANGUAGE_IDS",
    "SERVER_CANDIDATES",
    "Diagnostic",
    "FallbackIntelligence",
    "LspClient",
    "LspClientManager",
    "LspError",
    "LspHover",
    "LspLocation",
    "LspResponseError",
    "LspTimeoutError",
    "LspUnavailable",
    "WorkspaceSymbol",
    "cleanup_live_clients",
    "detect_language",
    "discover_server_commands",
    "encode_lsp_message",
    "format_diagnostic",
    "path_to_uri",
    "read_lsp_message",
    "uri_to_path",
]
