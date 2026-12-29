"""Child-side PTC runtime shim, compact Python signature stubs, and optional AST sandbox."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kimi_cli.soul.toolset import KimiToolset

_FORBIDDEN_STRICT_IMPORTS = frozenset(
    {
        "subprocess",
        "socket",
        "ctypes",
        "multiprocessing",
        "pty",
        "fcntl",
        "winreg",
        "signal",
        "shutil",
    }
)
_FORBIDDEN_STRICT_OS_CALLS = frozenset(
    {
        "system",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "kill",
    }
)


def _json_type_to_py(schema: dict[str, Any]) -> str:
    t = schema.get("type")
    if isinstance(t, list):
        parts = [_json_type_to_py({"type": item}) for item in t if isinstance(item, str)]
        return " | ".join(parts) if parts else "Any"
    mapping = {
        "string": "str",
        "integer": "int",
        "number": "float",
        "boolean": "bool",
        "array": "list[Any]",
        "object": "dict[str, Any]",
        "null": "None",
    }
    if isinstance(t, str):
        return mapping.get(t, "Any")
    for comb in ("anyOf", "oneOf"):
        branches = schema.get(comb)
        if isinstance(branches, list):
            parts = []
            for br in branches:
                if isinstance(br, dict):
                    pt = _json_type_to_py(br)
                    if pt not in parts:
                        parts.append(pt)
            if parts:
                return " | ".join(parts)
    return "Any"


def format_tool_signature(name: str, parameters: dict[str, Any] | None) -> str:
    """Format one compact Python stub line for a tool (~15-25 tokens)."""
    if not isinstance(parameters, dict):
        return f"{name}() -> ToolCallResult"
    props = parameters.get("properties")
    if not isinstance(props, dict) or not props:
        return f"{name}() -> ToolCallResult"
    required = set(parameters.get("required") or ())
    ordered_keys = sorted(props.keys(), key=lambda k: (0 if k in required else 1, k))
    args: list[str] = []
    for key in ordered_keys:
        pschema = props.get(key)
        py_type = _json_type_to_py(pschema) if isinstance(pschema, dict) else "Any"
        if key in required:
            args.append(f"{key}: {py_type}")
        else:
            default = pschema.get("default", None) if isinstance(pschema, dict) else None
            default_repr = repr(default) if len(repr(default)) <= 24 else "..."
            args.append(f"{key}: {py_type} = {default_repr}")
    return f"{name}({', '.join(args)}) -> ToolCallResult"


def format_ptc_tool_signatures(
    toolset: KimiToolset,
    *,
    allowlist: set[str] | None = None,
    include_deferred: bool = False,
) -> str:
    """Return compact one-line Python signatures for all PTC-callable tools.

    Deferred tools are skipped unless *include_deferred* is set, with one
    exception: a second-class tool that ``tool_search`` already activated is
    callable again, so its signature is included too. Hosts/test doubles that
    do not expose ``is_second_class`` / ``is_activated`` keep the old
    skip-all-deferred behavior.
    """
    lines: list[str] = []
    is_deferred = getattr(toolset, "is_deferred", None)
    is_second_class = getattr(toolset, "is_second_class", None)
    is_activated = getattr(toolset, "is_activated", None)
    for tool in sorted(toolset.all_registered_tools(), key=lambda t: t.name):
        name = tool.name
        if name == "python":
            continue
        if toolset.is_hidden(name):
            continue
        if not include_deferred and callable(is_deferred) and is_deferred(name):
            activated_second_class = (
                callable(is_second_class)
                and is_second_class(name) is True
                and callable(is_activated)
                and is_activated(name) is True
            )
            if not activated_second_class:
                continue
        if allowlist is not None and name not in allowlist:
            continue
        base = tool.base
        params = dict(base.parameters) if isinstance(base.parameters, dict) else {}
        lines.append(format_tool_signature(name, params))
    return "\n".join(lines)


def check_ptc_sandbox_ast(source: str) -> str | None:
    """Best-effort static linter for accidental PTC sandbox-rule misuse.

    This is defense-in-depth only — it is **not** a true OS security sandbox.
    It pattern-matches obvious forbidden imports/calls and can be trivially
    bypassed (aliasing, ``from ... import ...``, ``importlib``, ``getattr``,
    string-built names, ...). Real isolation must come from OS-level process
    and environment controls, never from this AST check alone.

    Returns an error message string if a forbidden pattern is detected, or
    ``None`` if the script is clean.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"Syntax error in PTC script: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_STRICT_IMPORTS:
                    return f"Strict PTC sandbox does not allow importing `{alias.name}`."
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".", 1)[0]
            if mod in _FORBIDDEN_STRICT_IMPORTS:
                return f"Strict PTC sandbox does not allow importing from `{node.module}`."
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in ("__import__", "eval", "exec"):
                return f"Strict PTC sandbox does not allow calling `{func.id}`."
            if (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
                and func.attr in _FORBIDDEN_STRICT_OS_CALLS
            ):
                return f"Strict PTC sandbox does not allow `os.{func.attr}`."
    return None


def build_ptc_launcher_source(user_script_path: str, rpc_timeout: float = 300.0) -> str:
    """Build the child launcher script exposing ``tools`` over the loopback IPC bridge.

    The launcher reads and immediately strips ``KIMIX_PTC_PORT`` / ``KIMIX_PTC_TOKEN``
    from ``os.environ`` before executing the user's script with its original filename
    so stack traces preserve exact user line numbers. *rpc_timeout* (seconds, clamped
    to at least 1.0) bounds each loopback socket request from the child side.
    """
    timeout_literal = repr(max(1.0, float(rpc_timeout)))
    return f'''# -*- coding: utf-8 -*-
import asyncio as _asyncio
import json as _json
import os as _os
import socket as _socket
import sys as _sys
import threading as _threading
import types as _types

_PTC_HOST = "127.0.0.1"
_PTC_PORT = int(_os.environ.pop("KIMIX_PTC_PORT"))
_PTC_TOKEN = _os.environ.pop("KIMIX_PTC_TOKEN")
_PTC_SCRIPT_PATH = {user_script_path!r}
_PTC_RPC_TIMEOUT = {timeout_literal}
_PTC_BATCH_ITEM_ERROR = (
    "Each batch item must be (tool_name, args_dict) or "
    "{{'name': tool_name, 'arguments': args_dict}}; example: "
    "tools.batch([('read', {{'file_path': 'a.py'}})])"
)

if _os.environ.get("KIMIX_PTC_NO_UTF8_RECONFIGURE") != "1":
    for _stream in (_sys.stdin, _sys.stdout, _sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


class ToolCallResult:
    """Structured result returned by ``tools.<name>(...)`` in PTC mode."""

    __slots__ = ("ok", "is_error", "output", "message", "brief")

    def __init__(self, data: dict) -> None:
        self.ok: bool = bool(data.get("ok", False))
        self.is_error: bool = bool(data.get("is_error", not self.ok))
        self.output = data.get("output", "")
        self.message: str = str(data.get("message", ""))
        self.brief: str = str(data.get("brief", ""))

    @property
    def text(self) -> str:
        if isinstance(self.output, str):
            return self.output
        if isinstance(self.output, list):
            parts = []
            for item in self.output:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                else:
                    parts.append(str(item))
            return "\\n".join(parts)
        return str(self.output)

    def json(self):
        return _json.loads(self.text)

    def raise_for_error(self) -> "ToolCallResult":
        if not self.ok:
            detail = self.message or self.brief or "Tool call failed"
            raise RuntimeError(detail)
        return self

    def unwrap(self) -> str:
        self.raise_for_error()
        return self.text

    def __bool__(self) -> bool:
        return self.ok

    def __repr__(self) -> str:
        preview = self.text[:120] + ("..." if len(self.text) > 120 else "")
        return f"ToolCallResult(ok={{self.ok}}, brief={{self.brief!r}}, text={{preview!r}})"


class _PTCToolsClient:
    """Thread-safe loopback JSON-RPC proxy exposing host tools to PTC scripts."""

    def __init__(self, host: str, port: int, token: str) -> None:
        self._host = host
        self._port = port
        self._token = token
        self._seq = 0
        self._seq_lock = _threading.Lock()

    def _next_id(self) -> int:
        with self._seq_lock:
            self._seq += 1
            return self._seq

    def _rpc(self, method: str, params: dict) -> dict:
        req = {{
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "auth": self._token,
            "method": method,
            "params": params,
        }}
        payload = (_json.dumps(req, separators=(",", ":")) + "\\n").encode("utf-8")
        with _socket.create_connection((self._host, self._port), timeout=_PTC_RPC_TIMEOUT) as sock:
            sock.sendall(payload)
            chunks = []
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                nl = data.find(b"\\n")
                if nl != -1:
                    chunks.append(data[:nl])
                    break
                chunks.append(data)
        raw = b"".join(chunks)
        if not raw:
            raise RuntimeError("PTC bridge closed connection without a response")
        resp = _json.loads(raw.decode("utf-8"))
        if "error" in resp and resp["error"] is not None:
            err = resp["error"]
            return {{
                "ok": False,
                "is_error": True,
                "output": "",
                "message": str(err.get("message", "PTC RPC error")),
                "brief": f"RPC error {{err.get('code', '')}}",
            }}
        return resp.get("result", {{}})

    def call(self, _tool_name: str, /, **kwargs) -> ToolCallResult:
        res = self._rpc("tools.call", {{"name": _tool_name, "arguments": kwargs}})
        return ToolCallResult(res)

    async def async_call(self, _tool_name: str, /, **kwargs) -> ToolCallResult:
        return await _asyncio.to_thread(self.call, _tool_name, **kwargs)

    def describe(self, tool_name: str) -> dict:
        return self._rpc("tools.describe", {{"name": tool_name}})

    def batch(self, calls) -> list[ToolCallResult]:
        items = []
        for item in calls:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], str)
            ):
                _name, _args = item[0], item[1]
            elif isinstance(item, dict):
                _name = item.get("name")
                if _name is None:
                    _name = item.get("tool", "")
                _args = item.get("arguments")
                if _args is None:
                    _args = item.get("args", {{}})
            else:
                raise ValueError(_PTC_BATCH_ITEM_ERROR)
            if not isinstance(_name, str) or not _name:
                raise ValueError(_PTC_BATCH_ITEM_ERROR)
            if _args is None:
                _args = {{}}
            if not isinstance(_args, dict):
                raise ValueError(_PTC_BATCH_ITEM_ERROR)
            items.append({{"name": _name, "arguments": dict(_args)}})
        res = self._rpc("tools.batch", {{"calls": items}})
        if isinstance(res, dict) and "results" in res:
            return [ToolCallResult(item) for item in res["results"]]
        return [ToolCallResult(res)]

    def signatures(self) -> str:
        res = self._rpc("tools.list", {{}})
        return str(res.get("signatures", ""))

    def list_names(self) -> list[str]:
        res = self._rpc("tools.list", {{}})
        return list(res.get("names", []))

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        def _invoke(**kwargs) -> ToolCallResult:
            return self.call(name, **kwargs)
        _invoke.__name__ = name
        return _invoke


tools = _PTCToolsClient(_PTC_HOST, _PTC_PORT, _PTC_TOKEN)

_mod = _types.ModuleType("kimix_tools")
_mod.tools = tools
_mod.ToolCallResult = ToolCallResult
_sys.modules["kimix_tools"] = _mod

with open(_PTC_SCRIPT_PATH, "r", encoding="utf-8") as _f:
    _user_src = _f.read()

_user_globals = {{
    "__name__": "__main__",
    "__file__": _PTC_SCRIPT_PATH,
    "__builtins__": __builtins__,
    "tools": tools,
    "ToolCallResult": ToolCallResult,
}}
exec(compile(_user_src, _PTC_SCRIPT_PATH, "exec"), _user_globals)
'''
