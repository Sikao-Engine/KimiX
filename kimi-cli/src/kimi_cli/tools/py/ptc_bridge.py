"""Host-side authenticated local loopback JSON-RPC bridge for Python PTC mode."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import secrets
from typing import TYPE_CHECKING, Any

import orjson

from kimi_cli import logger
from kimi_cli.tools.py.ptc_runtime import format_ptc_tool_signatures
from kosong.tooling import ToolReturnValue

if TYPE_CHECKING:
    from kimi_cli.soul.toolset import KimiToolset


def _serialize_tool_return(ret: ToolReturnValue) -> dict[str, Any]:
    """Convert a ``ToolReturnValue`` into a JSON-safe structured dict for PTC scripts."""
    output: Any = ret.output
    if isinstance(output, list):
        serialized_parts: list[Any] = []
        for part in output:
            text = getattr(part, "text", None)
            if isinstance(text, str):
                serialized_parts.append({"type": getattr(part, "type", "text"), "text": text})
            elif hasattr(part, "model_dump"):
                serialized_parts.append(part.model_dump(mode="json"))
            else:
                serialized_parts.append(str(part))
        output = serialized_parts
    elif not isinstance(output, (str, int, float, bool, type(None), dict)):
        text = getattr(output, "text", None)
        output = text if isinstance(text, str) else str(output)

    brief = ""
    if ret.display:
        first = ret.display[0]
        brief = str(getattr(first, "text", "") or "")

    return {
        "ok": not ret.is_error,
        "is_error": bool(ret.is_error),
        "output": output,
        "message": str(ret.message or ""),
        "brief": brief,
    }


class PTCBridgeServer:
    """Authenticated local loopback JSON-RPC server (``127.0.0.1:0``).

    Every request carries a per-run 256-bit bearer token and routes tool
    invocations through ``KimiToolset.handle_direct()``, preserving hooks,
    read-only guards, approvals, and argument repair while keeping intermediate
    tool outputs inside the child Python process.
    """

    def __init__(
        self,
        toolset: KimiToolset,
        *,
        parent_call_id: str = "ptc",
        allowlist: list[str] | None = None,
        max_calls: int = 64,
        max_concurrency: int = 8,
        per_call_timeout: float = 120.0,
    ) -> None:
        self._toolset = toolset
        self._parent_call_id = parent_call_id
        self._allowlist: set[str] | None = set(allowlist) if allowlist is not None else None
        self._max_calls = max(1, max_calls)
        self._per_call_timeout = max(1.0, per_call_timeout)
        self._token = secrets.token_urlsafe(32)
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._call_count = 0
        self._call_lock = asyncio.Lock()
        self._server: asyncio.Server | None = None
        self._port: int = 0
        self._in_flight: set[asyncio.Task[Any]] = set()
        self._closed = False

    @property
    def host(self) -> str:
        return "127.0.0.1"

    @property
    def port(self) -> int:
        return self._port

    @property
    def token(self) -> str:
        return self._token

    @property
    def call_count(self) -> int:
        return self._call_count

    async def start(self) -> int:
        self._server = await asyncio.start_server(
            self._handle_client,
            host="127.0.0.1",
            port=0,
            limit=4 * 1024 * 1024,
        )
        sockets = self._server.sockets
        if not sockets:
            raise RuntimeError("PTC loopback server failed to bind a socket")
        self._port = int(sockets[0].getsockname()[1])
        return self._port

    async def stop(self) -> None:
        self._closed = True
        tasks = list(self._in_flight)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._in_flight.clear()
        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await self._server.wait_closed()
            self._server = None

    def _is_authorized(self, candidate: Any) -> bool:
        if not isinstance(candidate, str) or not candidate:
            return False
        return hmac.compare_digest(candidate, self._token)

    def _allowed_tool_names(self) -> list[str]:
        names: list[str] = []
        # A frozenset on a real `KimiToolset`; empty for test doubles/hosts.
        second_class_tools = getattr(self._toolset, "second_class_tools", frozenset())
        if not isinstance(second_class_tools, frozenset | set):
            second_class_tools = frozenset()
        is_deferred = getattr(self._toolset, "is_deferred", None)
        for tool in sorted(self._toolset.all_registered_tools(), key=lambda t: t.name):
            if tool.name == "python" or self._toolset.is_hidden(tool.name):
                continue
            # A second-class/deferred tool is withheld from the model-facing
            # schema list until discovered, so it must not be advertised here.
            if tool.name in second_class_tools:
                continue
            if callable(is_deferred) and is_deferred(tool.name) is True:
                continue
            if self._allowlist is not None and tool.name not in self._allowlist:
                continue
            names.append(tool.name)
        return names

    async def _invoke_one(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if self._closed:
            return {
                "ok": False,
                "is_error": True,
                "output": "",
                "message": "PTC bridge is shutting down.",
                "brief": "Cancelled",
            }
        name = tool_name.strip()
        if not name:
            return {
                "ok": False,
                "is_error": True,
                "output": "",
                "message": "Tool name must not be empty.",
                "brief": "Invalid tool",
            }
        if name == "python":
            return {
                "ok": False,
                "is_error": True,
                "output": "",
                "message": "Recursive `python` tool call is not allowed inside PTC mode.",
                "brief": "Recursion blocked",
            }
        resolved = self._toolset.resolve_mcp_alias(name) or name
        is_deferred = getattr(self._toolset, "is_deferred", None)
        is_second_class = getattr(self._toolset, "is_second_class", None)
        is_activated = getattr(self._toolset, "is_activated", None)
        if callable(is_deferred) and is_deferred(resolved) is True:
            activated = (
                callable(is_activated) and is_activated(resolved) is True
            )
            second_class = (
                callable(is_second_class) and is_second_class(resolved) is True
            )
            # tool_search/mcp_invoke and activated second-class tools remain
            # callable; unactivated second-class and directly-called deferred
            # extension tools are rejected (use tool_search/mcp_invoke).
            if not (activated and second_class) and resolved not in {
                "tool_search",
                "mcp_invoke",
            }:
                return {
                    "ok": False,
                    "is_error": True,
                    "output": "",
                    "message": (
                        f"Tool `{resolved}` is deferred; call `tool_search` first."
                    ),
                    "brief": "Tool unavailable",
                }
        if self._allowlist is not None and resolved not in self._allowlist and name not in self._allowlist:
            return {
                "ok": False,
                "is_error": True,
                "output": "",
                "message": f"Tool `{name}` is not in ptc_tools allowlist.",
                "brief": "Tool not allowed",
            }

        async with self._call_lock:
            if self._call_count >= self._max_calls:
                return {
                    "ok": False,
                    "is_error": True,
                    "output": "",
                    "message": f"PTC subcall cap ({self._max_calls}) exceeded.",
                    "brief": "Call limit exceeded",
                }
            self._call_count += 1
            seq = self._call_count

        async with self._semaphore:
            call_id = f"{self._parent_call_id}:ptc:{seq}"
            task = asyncio.create_task(
                self._toolset.handle_direct(
                    resolved,
                    arguments if isinstance(arguments, dict) else {},
                    call_id=call_id,
                    bypass_step_dedup=True,
                    check_hidden=True,
                )
            )
            self._in_flight.add(task)
            try:
                ret = await asyncio.wait_for(task, timeout=self._per_call_timeout)
                return _serialize_tool_return(ret)
            except TimeoutError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
                return {
                    "ok": False,
                    "is_error": True,
                    "output": "",
                    "message": f"PTC subcall `{resolved}` timed out after {self._per_call_timeout}s.",
                    "brief": "Subcall timeout",
                }
            except asyncio.CancelledError:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
                raise
            except Exception as exc:
                logger.warning("PTC subcall `{name}` failed: {err}", name=resolved, err=exc)
                return {
                    "ok": False,
                    "is_error": True,
                    "output": "",
                    "message": f"PTC subcall `{resolved}` failed: {exc}",
                    "brief": "Subcall error",
                }
            finally:
                self._in_flight.discard(task)

    async def _dispatch(self, req: dict[str, Any]) -> dict[str, Any]:
        req_id = req.get("id")
        if not self._is_authorized(req.get("auth")):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32001, "message": "Rejected PTC bridge request"},
            }
        method = req.get("method")
        params = req.get("params") if isinstance(req.get("params"), dict) else {}

        if method == "tools.list":
            sigs = format_ptc_tool_signatures(
                self._toolset,
                allowlist=self._allowlist,
                include_deferred=False,
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"names": self._allowed_tool_names(), "signatures": sigs},
            }

        if method == "tools.call":
            name = str(params.get("name", ""))
            arguments = params.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            res = await self._invoke_one(name, arguments)
            return {"jsonrpc": "2.0", "id": req_id, "result": res}

        if method == "tools.batch":
            raw_calls = params.get("calls", [])
            if not isinstance(raw_calls, list):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "`calls` must be a list"},
                }
            coros = [
                self._invoke_one(
                    str(item.get("name", "")) if isinstance(item, dict) else "",
                    item.get("arguments", {}) if isinstance(item, dict) and isinstance(item.get("arguments"), dict) else {},
                )
                for item in raw_calls
            ]
            results = await asyncio.gather(*coros)
            return {"jsonrpc": "2.0", "id": req_id, "result": {"results": list(results)}}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Unknown PTC RPC method: {method}"},
        }

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw_line = await reader.readline()
            if not raw_line:
                return
            try:
                req = orjson.loads(raw_line)
            except orjson.JSONDecodeError:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Invalid JSON"},
                }
            else:
                if not isinstance(req, dict):
                    resp = {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32600, "message": "Invalid JSON-RPC request"},
                    }
                else:
                    resp = await self._dispatch(req)
            writer.write(orjson.dumps(resp) + b"\n")
            await writer.drain()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("PTC bridge client handler error", exc_info=True)
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
