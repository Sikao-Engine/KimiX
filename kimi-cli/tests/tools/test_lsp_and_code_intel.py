"""Phase 3 Part B tests: LSP client manager, fallback intelligence engine,
structured diagnostics (tools/kimix_lsp.py + session_bridge.py) and the
second-class consolidated ``code_intel`` tool.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest

from kimi_cli.lsp.client import (
    SERVER_CANDIDATES,
    Diagnostic,
    LspClientManager,
    detect_language,
    encode_lsp_message,
    path_to_uri,
    read_lsp_message,
    uri_to_path,
)
from kimi_cli.lsp.fallback import FallbackIntelligence, format_diagnostic
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.code_intel import CodeIntelParams, CodeIntelTool
from kimi_cli.tools.file import session_bridge as bridge
from kimi_cli.wire.types import ToolCall
from kosong.tooling import ToolOk

REPO_ROOT = Path(__file__).resolve().parents[3]


# ── fixture repository ───────────────────────────────────────────────────────


def _write_fixture_repo(root: Path) -> None:
    (root / "src" / "pkg").mkdir(parents=True, exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "src" / "pkg" / "__init__.py").write_text(
        "from .core import greet\n", encoding="utf-8"
    )
    (root / "src" / "pkg" / "core.py").write_text(
        '''"""Core module."""
from .helpers import helper_fn


def greet(name: str) -> str:
    """Greet someone."""
    return helper_fn(name)


class Greeter:
    """A greeter."""

    def say(self, text: str) -> str:
        return greet(text)
''',
        encoding="utf-8",
    )
    (root / "src" / "pkg" / "helpers.py").write_text(
        '''"""Helpers."""


def helper_fn(x: str) -> str:
    """Help."""
    return f"hi {x}"
''',
        encoding="utf-8",
    )
    (root / "tests" / "test_core.py").write_text(
        '''from pkg.core import greet


def test_greet() -> None:
    assert greet("a")
''',
        encoding="utf-8",
    )
    (root / "clean.py").write_text("x = 1\n", encoding="utf-8")
    (root / "broken.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
    (root / "bad.json").write_text('{"a": }', encoding="utf-8")
    (root / "bad.yaml").write_text("a: [1, 2\nb: 3\n", encoding="utf-8")
    (root / "bad.toml").write_text("[section\nkey = 1\n", encoding="utf-8")
    (root / "bad.xml").write_text("<root><child></root>\n", encoding="utf-8")


def _load_kimix_lsp():
    path = REPO_ROOT / "tools" / "kimix_lsp.py"
    spec = importlib.util.spec_from_file_location("kimix_lsp_phase3b", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── mock stdio LSP server script ─────────────────────────────────────────────

_MOCK_LSP_SERVER = r'''
import json
import os
import sys
from pathlib import Path

LOG = os.environ.get("MOCK_LSP_LOG", "")


def log(message):
    if not LOG:
        return
    try:
        with open(LOG, "a", encoding="utf-8") as fh:
            fh.write(message + "\n")
    except OSError:
        pass


def read_message():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            if headers:
                break
            continue
        key, _, value = line.decode("ascii", "replace").partition(":")
        headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length", "0") or 0)
    if length <= 0:
        return None
    return json.loads(sys.stdin.buffer.read(length))


def send(payload):
    body = json.dumps(payload).encode("utf-8")
    sys.stdout.buffer.write(
        b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n" + body
    )
    sys.stdout.buffer.flush()


def publish(uri, text):
    diagnostics = []
    if "BROKEN" in text:
        diagnostics.append(
            {
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 0, "character": 6},
                },
                "severity": 1,
                "code": "E001",
                "message": "mock broken",
                "source": "mock",
            }
        )
    send(
        {
            "jsonrpc": "2.0",
            "method": "textDocument/publishDiagnostics",
            "params": {"uri": uri, "diagnostics": diagnostics},
        }
    )


while True:
    msg = read_message()
    if msg is None:
        break
    method = msg.get("method")
    mid = msg.get("id")
    params = msg.get("params") or {}
    if method is not None:
        log(str(method))
    if method == "initialize":
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "capabilities": {
                        "definitionProvider": True,
                        "referencesProvider": True,
                        "hoverProvider": True,
                        "callHierarchyProvider": True,
                    }
                },
            }
        )
    elif method == "initialized":
        pass
    elif method == "textDocument/didOpen":
        publish(
            params["textDocument"]["uri"],
            params["textDocument"].get("text", ""),
        )
    elif method == "textDocument/didChange":
        changes = params.get("contentChanges") or []
        text = changes[0].get("text", "") if changes else ""
        publish(params["textDocument"]["uri"], text)
    elif method == "textDocument/definition":
        position = params.get("position") or {}
        if int(position.get("line", 0)) >= 98:
            # Deliberate hang: no response for the timeout-isolation test.
            continue
        uri = params["textDocument"]["uri"]
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "uri": uri,
                    "range": {
                        "start": {"line": 1, "character": 2},
                        "end": {"line": 1, "character": 8},
                    },
                },
            }
        )
    elif method == "textDocument/references":
        uri = params["textDocument"]["uri"]
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": [
                    {
                        "uri": uri,
                        "range": {
                            "start": {"line": 1, "character": 2},
                            "end": {"line": 1, "character": 8},
                        },
                    }
                ],
            }
        )
    elif method == "textDocument/hover":
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": {
                    "contents": {
                        "kind": "markdown",
                        "value": "```python\ndef mock_fn(x: int) -> int\n```",
                    }
                },
            }
        )
    elif method == "workspace/symbol":
        uri = (Path.cwd() / "sample.py").as_uri()
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": [
                    {
                        "name": "mock_fn",
                        "kind": 12,
                        "location": {
                            "uri": uri,
                            "range": {
                                "start": {"line": 2, "character": 4},
                                "end": {"line": 2, "character": 11},
                            },
                        },
                    }
                ],
            }
        )
    elif method == "textDocument/prepareCallHierarchy":
        uri = params["textDocument"]["uri"]
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": [
                    {
                        "name": "mock_fn",
                        "kind": 12,
                        "uri": uri,
                        "range": {
                            "start": {"line": 0, "character": 0},
                            "end": {"line": 3, "character": 0},
                        },
                        "selectionRange": {
                            "start": {"line": 0, "character": 4},
                            "end": {"line": 0, "character": 11},
                        },
                    }
                ],
            }
        )
    elif method == "callHierarchy/incomingCalls":
        item = params.get("item") or {}
        send(
            {
                "jsonrpc": "2.0",
                "id": mid,
                "result": [
                    {
                        "from": {
                            "name": "caller_fn",
                            "kind": 12,
                            "uri": item.get("uri", ""),
                            "range": {
                                "start": {"line": 5, "character": 0},
                                "end": {"line": 7, "character": 0},
                            },
                            "selectionRange": {
                                "start": {"line": 5, "character": 4},
                                "end": {"line": 5, "character": 13},
                            },
                        },
                        "fromRanges": [
                            {
                                "start": {"line": 6, "character": 4},
                                "end": {"line": 6, "character": 11},
                            }
                        ],
                    }
                ],
            }
        )
    elif method == "callHierarchy/outgoingCalls":
        send({"jsonrpc": "2.0", "id": mid, "result": []})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": mid, "result": None})
    elif method == "exit":
        break
    else:
        if mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": None})
'''


@pytest.fixture
def mock_lsp_script(tmp_path: Path) -> Path:
    script = tmp_path / "mock_lsp_server.py"
    script.write_text(_MOCK_LSP_SERVER, encoding="utf-8")
    return script


def _write_sample_python(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    target = root / "sample.py"
    target.write_text(
        "def mock_fn(x: int) -> int:\n    return x\nBROKEN\n", encoding="utf-8"
    )
    return target


# ═══════════════════════════════════════════════════════════════════════════
# 1. code_intel is second-class: withholding, discovery, gate, manifest
# ═══════════════════════════════════════════════════════════════════════════


def _tool_call(name: str, arguments: dict[str, Any], call_id: str = "tc-1") -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(arguments).decode("utf-8")
        ),
    )


async def _handle(toolset: KimiToolset, tool_call: ToolCall):
    result = toolset.handle(tool_call)
    if isinstance(result, asyncio.Task):
        return await result
    return result


class _SpyCodeIntel(CodeIntelTool):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.recorded: list[CodeIntelParams] = []

    async def __call__(self, params: CodeIntelParams):  # type: ignore[override]
        self.recorded.append(params)
        return ToolOk(output="EXECUTED code_intel", brief="ok")


async def test_code_intel_is_first_class_false_gated_and_discoverable(
    runtime: Any, session: Any
) -> None:
    tool = _SpyCodeIntel(runtime=runtime, session=session, enable_lsp=False)
    toolset = KimiToolset()
    toolset.add(tool, source="builtin")

    # Absent from the initial tool list/schema surfaces.
    assert "code_intel" not in {t.name for t in toolset.tools}
    assert "code_intel" not in {t.name for t in toolset.sorted_tools}
    assert "code_intel" in {t.name for t in toolset.all_registered_tools()}
    assert toolset.is_second_class("code_intel") is True
    assert toolset.is_deferred("code_intel") is True
    assert CodeIntelTool.first_class is False
    assert CodeIntelTool.name == "code_intel"

    search_tool = toolset.find("tool_search")
    assert search_tool is not None
    assert "`code_intel`" in search_tool.base.description

    marker = "hybrid lexical+symbol repository search"
    assert marker in CodeIntelTool.description
    initial_dump = orjson.dumps(
        [t.model_dump() for t in toolset.sorted_tools]
    ).decode("utf-8")
    assert marker not in initial_dump
    assert "Code intelligence over the workspace" not in initial_dump

    # Direct call before tool_search is rejected WITHOUT executing tool logic.
    rejected = await _handle(
        toolset, _tool_call("code_intel", {"action": "repo_map"})
    )
    assert rejected.return_value.is_error is True
    assert rejected.return_value.brief == "Call tool_search first"
    assert "tool_search" in rejected.return_value.message
    assert rejected.return_value.output == ""
    assert tool.recorded == []

    # Discoverable through tool_search and its full schema is revealed there.
    found = await _handle(
        toolset, _tool_call("tool_search", {"exact_name": "code_intel"}, "tc-s")
    )
    assert found.return_value.is_error is False
    payload = orjson.loads(found.return_value.output)
    assert "code_intel" in payload["activated"]
    entry = payload["tools"][0]
    assert entry["name"] == "code_intel"
    assert entry["tier"] == "second_class"
    assert marker in entry["description"]
    params_props = entry["parameters"]["properties"]
    assert params_props["action"]["enum"] == [
        "repo_map",
        "outline",
        "definition",
        "references",
        "hover",
        "diagnostics",
        "call_graph",
        "dependency_closure",
        "search",
    ]

    # After discovery the tool executes.
    executed = await _handle(
        toolset, _tool_call("code_intel", {"action": "repo_map"}, "tc-2")
    )
    assert executed.return_value.is_error is False
    assert executed.return_value.output == "EXECUTED code_intel"
    assert len(tool.recorded) == 1
    assert tool.recorded[0].action == "repo_map"

    # Activation only opens the gate; the schema stays withheld from the tool list.
    assert "code_intel" not in {t.name for t in toolset.sorted_tools}


def test_code_intel_registered_in_agent_manifests() -> None:
    agent_yaml = (
        REPO_ROOT / "kimi-cli" / "src" / "kimi_cli" / "agents" / "default" / "agent.yaml"
    ).read_text(encoding="utf-8")
    assert "kimi_cli.tools.code_intel:code_intel" in agent_yaml
    for name in ("agent_worker.json", "agent_subagent.json", "agent_readonly.json"):
        data = orjson.loads((REPO_ROOT / "src" / "kimix" / name).read_bytes())
        assert "kimi_cli.tools.code_intel:code_intel" in data["agent"]["tools"], name


# ═══════════════════════════════════════════════════════════════════════════
# 2. Built-in fallback intelligence engine (zero external LSP binaries)
# ═══════════════════════════════════════════════════════════════════════════


def test_fallback_diagnostics_python_and_structured_formats(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_fixture_repo(root)
    fb = FallbackIntelligence(root)

    broken = root / "broken.py"
    diags = fb.diagnostics(broken)
    assert len(diags) == 1
    diag = diags[0]
    assert isinstance(diag, Diagnostic)
    assert Path(diag.path) == broken.resolve()
    assert diag.line == 1
    assert diag.col >= 1
    assert diag.severity == "error"
    assert diag.code == "SyntaxError"
    assert "invalid syntax" in diag.message
    rendered = format_diagnostic(diag)
    assert f":{diag.line}:{diag.col}:" in rendered
    assert "SyntaxError" in rendered and "invalid syntax" in rendered

    # Clean Python file: no diagnostics once external linters are disabled.
    assert (
        fb.diagnostics(root / "src" / "pkg" / "core.py", run_external=False) == []
    )
    assert fb.diagnostics(root / "clean.py", run_external=False) == []

    # Structured formats are validated with zero external binaries.
    for rel in ("bad.json", "bad.yaml", "bad.toml", "bad.xml"):
        found = fb.diagnostics(root / rel)
        assert found, f"expected a diagnostic for {rel}"
        first = found[0]
        assert Path(first.path) == (root / rel).resolve()
        assert first.line >= 1 and first.col >= 1
        assert first.severity == "error"
        assert first.message
        assert first.code

    # Missing files degrade to no diagnostics (never raise).
    assert fb.diagnostics(root / "does_not_exist.py") == []
    # Unknown extension -> no diagnostics.
    assert fb.diagnostics(root / "unknown.bin") == []
    # In-memory content (newly written text before it hits disk) is diagnosed too.
    virtual = fb.diagnostics(
        root / "virtual_new.py", text="def broken(:\n", run_external=False
    )
    assert virtual and virtual[0].line == 1 and virtual[0].code == "SyntaxError"


def test_fallback_definition_references_hover_call_graph_workspace_symbols(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    _write_fixture_repo(root)
    fb = FallbackIntelligence(root)
    core = root / "src" / "pkg" / "core.py"
    helpers = root / "src" / "pkg" / "helpers.py"
    tests = root / "tests" / "test_core.py"

    # Imported definition: cursor on helper_fn() call in core.py line 7.
    imported = fb.definition(core, 7, 15)
    assert len(imported) == 1
    assert Path(imported[0].path) == helpers.resolve()
    assert (imported[0].line, imported[0].col) == (4, 1)
    assert imported[0].symbol == "helper_fn"

    # Local definition: cursor on greet name.
    local = fb.definition(core, 5, 5)
    assert local and Path(local[0].path) == core.resolve()
    assert (local[0].line, local[0].col) == (5, 1)
    assert local[0].symbol == "greet"

    # Dotted class.method definition.
    method = fb.definition(symbol="Greeter.say")
    assert method and Path(method[0].path) == core.resolve()
    assert (method[0].line, method[0].col) == (13, 5)

    # Cross-module imported definition from the test file (src layout).
    from_test = fb.definition(tests, 5, 12)
    assert from_test and Path(from_test[0].path) == core.resolve()
    assert from_test[0].line == 5

    # Workspace-wide references (declarations + imports + call sites).
    refs = fb.references("greet", limit=50)
    locations = {(Path(r.path).name, r.line, r.col) for r in refs}
    assert ("core.py", 5, 1) in locations
    assert ("core.py", 14, 16) in locations
    assert ("test_core.py", 5, 12) in locations
    assert ("__init__.py", 1, 19) in locations
    assert all(Path(r.path).is_absolute() for r in refs)

    # Position-based references.
    refs_pos = fb.references(path=core, line=14, col=16, limit=50)
    assert {(Path(r.path).name, r.line) for r in refs_pos} >= {
        ("core.py", 5),
        ("test_core.py", 5),
    }

    # Hover: signature, return annotation, docstring.
    hover = fb.hover(core, 5, 5)
    assert hover is not None
    assert "def greet(name: str) -> str" in hover.contents
    assert "Greet someone." in hover.contents
    assert Path(hover.path) == core.resolve()
    assert (hover.line, hover.col) == (5, 1)

    hover_imported = fb.hover(core, 7, 15)
    assert hover_imported is not None
    assert "def helper_fn(x: str) -> str" in hover_imported.contents
    assert "Help." in hover_imported.contents
    assert Path(hover_imported.path) == helpers.resolve()
    assert hover_imported.line == 4

    hover_symbol = fb.hover(symbol="Greeter.say")
    assert hover_symbol is not None
    assert "def say(self, text: str) -> str" in hover_symbol.contents
    assert "A greeter." not in hover_symbol.contents  # method doc, not class doc

    # Call graph from AST call sites.
    graph = fb.call_graph("greet", direction="both", depth=2)
    assert graph["found"] is True
    assert graph["definition"]["line"] == 5
    assert Path(graph["definition"]["path"]) == core.resolve()
    caller_symbols = {c["symbol"] for c in graph["callers"]}
    assert {"Greeter.say", "test_greet"} <= caller_symbols
    site = next(c for c in graph["callers"] if c["symbol"] == "Greeter.say")
    assert site["call_site"]["line"] == 14
    assert Path(site["call_site"]["path"]) == core.resolve()
    assert graph["callees"], "expected helper_fn callee"
    callee = graph["callees"][0]
    assert callee["name"] == "helper_fn" and callee["resolved"] is True
    assert Path(callee["path"]) == helpers.resolve()
    assert callee["line"] == 4
    assert callee["call_site"]["line"] == 7

    only_callers = fb.call_graph("greet", direction="callers", depth=1)
    assert only_callers["callers"] and not only_callers["callees"]
    only_callees = fb.call_graph("greet", direction="callees", depth=1)
    assert only_callees["callees"] and not only_callees["callers"]

    # Position-based call graph: line inside greet body resolves the containing function.
    graph_pos = fb.call_graph(path=core, line=7, col=12)
    assert graph_pos["found"] is True and graph_pos["symbol"] == "greet"

    # Ranked workspace symbol lookup (rapidfuzz).
    symbols = fb.workspace_symbols("greet", limit=10)
    assert symbols
    assert symbols[0].name == "greet" and symbols[0].full_name == "greet"
    assert Path(symbols[0].path) == core.resolve()
    assert (symbols[0].line, symbols[0].col) == (5, 1)
    assert any(s.full_name == "Greeter.say" for s in symbols)
    fuzzy = fb.workspace_symbols("helper", limit=10)
    assert fuzzy and fuzzy[0].name == "helper_fn"
    assert fuzzy[0].score > 0


async def test_fallback_async_wrappers_run_off_loop(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    _write_fixture_repo(root)
    fb = FallbackIntelligence(root)
    core = root / "src" / "pkg" / "core.py"

    assert (await fb.adefinition(core, 7, 15))[0].symbol == "helper_fn"
    assert await fb.areferences("greet", limit=10)
    hover = await fb.ahover(core, 5, 5)
    assert hover is not None and "def greet" in hover.contents
    graph = await fb.acall_graph("greet", direction="both", depth=1)
    assert graph["found"] is True
    symbols = await fb.aworkspace_symbols("greet", 5)
    assert symbols and symbols[0].name == "greet"
    diags = await fb.adiagnostics(root / "broken.py")
    assert diags and diags[0].code == "SyntaxError"


async def test_lsp_manager_returns_none_with_zero_servers_and_fallback_works(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    _write_fixture_repo(root)
    core = root / "src" / "pkg" / "core.py"
    tests = root / "tests" / "test_core.py"

    # Explicit empty override map: deterministic zero external LSP binaries.
    manager = LspClientManager(root, timeout=0.2, servers={})
    assert manager.is_available("python") is False
    assert await manager.definition(core, 5, 1) is None
    assert await manager.references(core, 5, 1) is None
    assert await manager.hover(core, 5, 1) is None
    assert await manager.diagnostics(core) is None
    assert await manager.workspace_symbols("greet") is None
    assert await manager.call_graph(core, 5, 1) is None
    # Unsupported language file degrades cleanly.
    assert await manager.definition(root / "notes.txt", 1, 1) is None
    await manager.close()

    # A configured-but-missing executable also degrades cleanly.
    missing = LspClientManager(
        root,
        timeout=0.2,
        servers={"python": [["definitely-not-an-lsp-binary-xyz", "--stdio"]]},
    )
    assert await missing.definition(core, 5, 1) is None
    await missing.close()

    # The fallback engine still answers every query accurately.
    fb = FallbackIntelligence(root)
    assert fb.definition(core, 7, 15)[0].symbol == "helper_fn"
    assert fb.references("greet", limit=20)
    assert fb.hover(core, 5, 5) is not None
    assert fb.call_graph("greet")["found"] is True
    assert fb.workspace_symbols("greet")
    assert fb.definition(tests, 5, 12)[0].line == 5


# ═══════════════════════════════════════════════════════════════════════════
# 3. code_intel tool actions (repo_map/outline/dependency_closure/search/...)
# ═══════════════════════════════════════════════════════════════════════════


async def test_code_intel_repo_map_outline_dependency_closure_search(
    runtime: Any, session: Any, temp_work_dir: Any
) -> None:
    root = Path(str(temp_work_dir))
    _write_fixture_repo(root)
    tool = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)

    res = await tool(CodeIntelParams(action="repo_map", token_budget=800))
    assert not res.is_error
    assert "src/pkg/core.py" in res.output
    assert "src/pkg/helpers.py" in res.output
    assert "greet" in res.output

    res = await tool(
        CodeIntelParams(action="outline", path="src/pkg/core.py", token_budget=600)
    )
    assert not res.is_error
    assert "def greet(name: str) -> str" in res.output
    assert "L5-L7" in res.output
    assert "class Greeter" in res.output
    assert "Greet someone." in res.output

    missing = await tool(CodeIntelParams(action="outline", path="missing_file.py"))
    assert missing.is_error

    res = await tool(
        CodeIntelParams(
            action="dependency_closure",
            path="src/pkg/core.py",
            depth=2,
            token_budget=2500,
            include_tests=True,
        )
    )
    assert not res.is_error
    assert "src/pkg/core.py" in res.output
    assert "src/pkg/helpers.py" in res.output
    assert "tests/test_core.py" in res.output
    assert "helper_fn" in res.output

    res = await tool(
        CodeIntelParams(
            action="dependency_closure",
            path="src/pkg/core.py",
            depth=2,
            token_budget=2500,
            include_tests=False,
        )
    )
    assert not res.is_error
    assert "test_core.py" not in res.output
    assert "helpers.py" in res.output

    res = await tool(
        CodeIntelParams(action="search", query="helper_fn greet", token_budget=1200)
    )
    assert not res.is_error
    assert "src/pkg/helpers.py" in res.output or "src/pkg/core.py" in res.output
    assert "helper_fn" in res.output or "greet" in res.output

    empty = await tool(CodeIntelParams(action="search", query=""))
    assert empty.is_error

    # Retrieval telemetry records code_intel calls (failure-isolated).
    from kimi_cli.repo.metrics import read_retrieval_metrics

    records = [
        r for r in read_retrieval_metrics(session) if r.get("tool") == "code_intel"
    ]
    assert records, "code_intel calls should be recorded in retrieval metrics"


async def test_code_intel_language_actions_use_fallback(
    runtime: Any, session: Any, temp_work_dir: Any
) -> None:
    root = Path(str(temp_work_dir))
    _write_fixture_repo(root)
    tool = CodeIntelTool(runtime=runtime, session=session, enable_lsp=False)

    res = await tool(
        CodeIntelParams(action="definition", path="src/pkg/core.py", line=7, col=15)
    )
    assert not res.is_error
    assert "src/pkg/helpers.py:4:1" in res.output
    assert "helper_fn" in res.output

    res = await tool(CodeIntelParams(action="definition", symbol="Greeter.say"))
    assert not res.is_error
    assert "src/pkg/core.py:13:5" in res.output

    res = await tool(
        CodeIntelParams(action="references", symbol="greet", limit=10)
    )
    assert not res.is_error
    assert "src/pkg/core.py:5:1" in res.output
    assert "tests/test_core.py:5:12" in res.output

    res = await tool(
        CodeIntelParams(action="hover", path="src/pkg/core.py", line=5, col=5)
    )
    assert not res.is_error
    assert "def greet(name: str) -> str" in res.output
    assert "Greet someone." in res.output

    res = await tool(CodeIntelParams(action="diagnostics", path="broken.py"))
    assert not res.is_error
    assert "broken.py:1:" in res.output
    assert "SyntaxError" in res.output
    assert "invalid syntax" in res.output

    res = await tool(CodeIntelParams(action="diagnostics", path="clean.py"))
    assert not res.is_error
    assert "clean" in res.output.lower()

    res = await tool(
        CodeIntelParams(action="call_graph", symbol="greet", direction="both", depth=2)
    )
    assert not res.is_error
    assert "Callers (2)" in res.output
    assert "Greeter.say" in res.output
    assert "test_greet" in res.output
    assert "Callees (1)" in res.output
    assert "helper_fn" in res.output
    assert "helpers.py:4:1" in res.output

    # Missing target parameters produce clean ToolError responses.
    missing = await tool(CodeIntelParams(action="definition"))
    assert missing.is_error
    missing = await tool(CodeIntelParams(action="diagnostics"))
    assert missing.is_error


# ═══════════════════════════════════════════════════════════════════════════
# 4. Real stdio LSP client protocol: mock server handshake/queries/timeout
# ═══════════════════════════════════════════════════════════════════════════


def test_lsp_framing_helpers_roundtrip() -> None:
    payload = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    raw = encode_lsp_message(payload)
    assert raw.startswith(b"Content-Length: ")
    header, _, body = raw.partition(b"\r\n\r\n")
    assert int(header.split(b":", 1)[1].strip()) == len(body)
    assert orjson.loads(body) == payload

    uri = path_to_uri(Path(__file__))
    assert uri.startswith("file://")
    assert uri_to_path(uri).resolve().samefile(Path(__file__).resolve())
    assert detect_language("a.py") == "python"
    assert detect_language("a.tsx") == "typescript"
    assert detect_language("a.rs") == "rust"
    assert detect_language("a.txt") is None
    assert set(SERVER_CANDIDATES) >= {
        "python",
        "typescript",
        "javascript",
        "c",
        "cpp",
        "rust",
        "go",
    }


async def test_lsp_client_roundtrips_read_message() -> None:
    reader = asyncio.StreamReader()
    payload = {"jsonrpc": "2.0", "id": 7, "result": {"ok": True}}
    body = orjson.dumps(payload)
    reader.feed_data(
        f"Content-Length: {len(body)}\r\nContent-Type: application/vscode-jsonrpc; charset=utf-8\r\n\r\n".encode()
        + body
    )
    reader.feed_eof()
    assert await read_lsp_message(reader) == payload
    assert await read_lsp_message(reader) is None


async def test_mock_lsp_server_handshake_and_queries(
    tmp_path: Path, mock_lsp_script: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    target = _write_sample_python(root)
    log_path = tmp_path / "mock_lsp.log"
    monkeypatch.setenv("MOCK_LSP_LOG", str(log_path))

    manager = LspClientManager(
        root,
        timeout=1.5,
        servers={"python": [[sys.executable, str(mock_lsp_script), "--stdio"]]},
    )
    try:
        assert manager.is_available("python") is True
        assert manager.is_available("go") is False

        defs = await manager.definition(target, 1, 5)
        assert defs, "definition returned nothing"
        assert len(defs) == 1
        # Wire position is 0-based; public API converts to 1-based.
        assert (defs[0].line, defs[0].col) == (2, 3)
        assert (defs[0].end_line, defs[0].end_col) == (2, 9)
        assert Path(defs[0].path) == target.resolve()

        refs = await manager.references(target, 1, 5)
        assert refs and (refs[0].line, refs[0].col) == (2, 3)

        hover = await manager.hover(target, 1, 5)
        assert hover is not None
        assert "def mock_fn(x: int) -> int" in hover.contents
        assert Path(hover.path) == target.resolve()

        diags = await manager.diagnostics(target)
        assert diags is not None and len(diags) == 1
        diag = diags[0]
        assert Path(diag.path) == target.resolve()
        assert (diag.line, diag.col) == (1, 1)
        assert diag.severity == "error"
        assert diag.code == "E001"
        assert diag.message == "mock broken"
        assert diag.source == "mock"

        # didChange re-publishes clean diagnostics for the rewritten file.
        target.write_text("def mock_fn(x: int) -> int:\n    return x\n", encoding="utf-8")
        clean = await manager.diagnostics(target)
        assert clean == []

        symbols = await manager.workspace_symbols("mock")
        assert symbols and len(symbols) == 1
        sym = symbols[0]
        assert sym.name == "mock_fn" and sym.kind == "function"
        assert (sym.line, sym.col) == (3, 5)
        assert Path(sym.path) == (root / "sample.py").resolve()

        graph = await manager.call_graph(target, 1, 5, direction="both", depth=1)
        assert graph is not None
        assert graph["symbol"] == "mock_fn"
        assert graph["definition"] is not None
        assert graph["callers"], "expected incoming call"
        caller = graph["callers"][0]
        assert caller["symbol"] == "caller_fn"
        assert (caller["line"], caller["col"]) == (6, 5)
        assert caller["call_site"]["line"] == 7
        assert graph["callees"] == []

        # Protocol handshake happened on the wire.
        log_text = log_path.read_text(encoding="utf-8")
        for method in ("initialize", "initialized", "textDocument/didOpen"):
            assert method in log_text
    finally:
        await manager.close()
    assert manager._clients == {}


async def test_lsp_client_timeout_and_failure_isolation(
    tmp_path: Path, mock_lsp_script: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    target = _write_sample_python(root)
    monkeypatch.delenv("MOCK_LSP_LOG", raising=False)

    manager = LspClientManager(
        root,
        timeout=0.35,
        servers={"python": [[sys.executable, str(mock_lsp_script), "--stdio"]]},
    )
    try:
        # Mock hangs on definition requests at 0-based line >= 98 (1-based 99).
        started = time.monotonic()
        result = await manager.definition(target, 99, 1)
        elapsed = time.monotonic() - started
        assert result is None
        assert elapsed < 2.0, f"request timeout not bounded: {elapsed:.2f}s"
        # The client/server stay usable after the timeout.
        ok = await manager.definition(target, 1, 5)
        assert ok and (ok[0].line, ok[0].col) == (2, 3)
    finally:
        await manager.close()

    # Server that crashes immediately at startup -> unavailable, no exception.
    crash_script = tmp_path / "crash_lsp.py"
    crash_script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
    crashing = LspClientManager(
        root,
        timeout=0.35,
        servers={"python": [[sys.executable, str(crash_script), "--stdio"]]},
    )
    started = time.monotonic()
    try:
        assert await crashing.definition(target, 1, 5) is None
        assert await crashing.hover(target, 1, 5) is None
        assert await crashing.diagnostics(target) is None
        assert time.monotonic() - started < 3.0
    finally:
        await crashing.close()

    # Missing executable -> unavailable, no exception.
    missing = LspClientManager(
        root,
        timeout=0.2,
        servers={"python": [["definitely-not-installed-lsp-xyz", "--stdio"]]},
    )
    try:
        assert await missing.definition(target, 1, 5) is None
    finally:
        await missing.close()


async def test_lsp_idle_reap_closes_client(
    tmp_path: Path, mock_lsp_script: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "workspace"
    target = _write_sample_python(root)
    monkeypatch.delenv("MOCK_LSP_LOG", raising=False)

    manager = LspClientManager(
        root,
        timeout=1.0,
        idle_timeout=0.05,
        servers={"python": [[sys.executable, str(mock_lsp_script), "--stdio"]]},
    )
    try:
        assert await manager.definition(target, 1, 5)
        client = manager._clients["python"]
        assert client.running
        await asyncio.sleep(0.1)
        closed = await manager.reap_idle()
        assert closed == 1
        assert manager._clients == {}
        assert not client.running
    finally:
        await manager.close()


# ═══════════════════════════════════════════════════════════════════════════
# 5. Structured diagnostics in tools/kimix_lsp.py & session_bridge.py
# ═══════════════════════════════════════════════════════════════════════════


def test_kimix_lsp_after_tool_structured_diagnostics_catch_introduced_error(
    tmp_path: Path,
) -> None:
    mod = _load_kimix_lsp()
    bad = tmp_path / "introduced_bad.py"

    # Brand-new file: silent before it exists, noisy after it is written bad.
    before = mod.syntax_after_tool(
        {"tool": "write", "action": "write", "path": str(bad), "paths": None, "cwd": None}
    )
    assert before["message"] == ""
    assert before["diagnostics"] == []

    bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
    after = mod.syntax_after_tool(
        {"tool": "write", "action": "write", "path": str(bad), "paths": None, "cwd": None}
    )
    assert after["message"]
    assert f"{bad}:1:" in after["message"]
    assert "invalid syntax" in after["message"]
    diagnostics = after["diagnostics"]
    assert len(diagnostics) == 1
    diag = diagnostics[0]
    assert set(diag) == {"path", "line", "col", "severity", "code", "message"}
    assert diag["path"] == str(bad)
    assert diag["line"] == 1
    assert diag["col"] >= 1
    assert diag["severity"] == "error"
    assert diag["code"] == "SyntaxError"
    assert "invalid syntax" in diag["message"]

    # Fixing the content clears stale diagnostics (cache-busted recheck).
    bad.write_text("x = 1\n", encoding="utf-8")
    fixed = mod.syntax_after_tool(
        {"tool": "edit", "action": "edit", "path": str(bad), "paths": None, "cwd": None}
    )
    assert fixed["message"] == ""
    assert fixed["diagnostics"] == []

    # before_tool also carries structured diagnostics for an existing bad file.
    bad2 = tmp_path / "existing_bad.py"
    bad2.write_text("def nope(:\n", encoding="utf-8")
    before2 = mod.syntax_before_tool(
        {"tool": "edit", "action": "edit", "path": str(bad2), "paths": None, "cwd": None}
    )
    assert before2["message"]
    assert before2["diagnostics"]
    assert before2["diagnostics"][0]["path"] == str(bad2)
    assert before2["diagnostics"][0]["line"] == 1
    assert before2["diagnostics"][0]["code"] == "SyntaxError"


async def test_session_bridge_after_tool_details_structured_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kimi_agent_sdk._server_process as sdk_registry
    from kimi_cli.session_server import JsonRpcServer, MethodRegistry

    mod = _load_kimix_lsp()
    registry = MethodRegistry()
    registry.register("before_tool", mod.syntax_before_tool)
    registry.register("after_tool", mod.syntax_after_tool)
    server = JsonRpcServer(registry, host="127.0.0.1", port=0)
    host, port = await server.start_tcp()
    entry = SimpleNamespace(
        ready=True,
        process=SimpleNamespace(returncode=None),
        network="tcp",
        address=host,
        port=port,
    )
    monkeypatch.setattr(sdk_registry, "get_live_server_processes", lambda: [entry])
    bridge.clear_last_diagnostics()
    try:
        bad = tmp_path / "bridge_bad.py"
        bad.write_text("def broken(:\n    pass\n", encoding="utf-8")
        reply = await bridge.after_tool_details(
            "write", "write", path=str(bad), cwd=str(tmp_path)
        )
        assert reply is not None
        assert reply.message is not None
        assert f"{bad}:1:" in reply.message
        assert "invalid syntax" in reply.message
        assert len(reply.diagnostics) == 1
        diag = reply.diagnostics[0]
        assert diag.path == str(bad)
        assert diag.line == 1
        assert diag.code == "SyntaxError"
        assert "invalid syntax" in diag.message

        cached = bridge.get_last_diagnostics(str(bad))
        assert cached and cached[0]["code"] == "SyntaxError"
        assert cached[0]["line"] == 1 and cached[0]["path"] == str(bad)

        # Legacy string API preserves the exact message.
        assert (
            await bridge.after_tool("write", "write", path=str(bad), cwd=str(tmp_path))
            == reply.message
        )

        # A clean write returns no message and clears cached diagnostics.
        bad.write_text("x = 1\n", encoding="utf-8")
        clean_reply = await bridge.after_tool_details(
            "write", "write", path=str(bad), cwd=str(tmp_path)
        )
        assert clean_reply is not None
        assert clean_reply.message is None
        assert clean_reply.diagnostics == []
        assert bridge.get_last_diagnostics(str(bad)) == []
        assert (
            await bridge.after_tool("write", "write", path=str(bad), cwd=str(tmp_path))
            is None
        )
    finally:
        bridge.clear_last_diagnostics()
        await server.stop()
