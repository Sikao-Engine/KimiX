"""Session-server bridge for the file tools' ``connect`` parameter.

Before a file tool runs its core logic, :func:`before_tool` asks every live
session-server sub-process (the SDK ``kimi_agent_sdk._server_process`` live
registry) for extra information about the file about to be touched, and the
reply is appended to the tool result's ``message`` via :func:`merge_message`.

The bridge is an *enhancement channel only*: every failure mode (import
cycle, empty registry, connection refused, timeout, JSON-RPC error,
malformed result) is swallowed, logged, and degrades to "no extra
information". It must NEVER break a tool call.

Contract: ``docs/tool_connect_bridge.md`` (repo root ``docs/``).

Single-flight (one ``connect`` per file at a time)
--------------------------------------------------
Several file tools may run *concurrently* against the same file (a model step
emits ``read`` + ``edit`` + ``write`` on one path and the toolset dispatches
them as parallel tasks). Sending one ``before_tool`` RPC per call would hit the
server several times for the same target with redundant work.

:func:`before_tool` therefore coalesces: the first caller for a target set
starts the RPC, later callers that target the same file(s) in the same ``cwd``
with the same ``(tool_name, action)`` join that in-flight request and share its
answer instead of opening their own connection ("one connect at a time,
redundant ones removed"). The tool/action are part of the key so a concurrent
``read`` and ``write`` on one path never share a response. The in-flight
entry is dropped as soon as the request settles, so a *sequential* later call
still gets a fresh answer — no TTL cache, no stale diagnostics.

:func:`after_tool` runs after an atomic write/edit succeeded and sends a fresh
``after_tool`` RPC (never coalesced) so the server can diagnose the newly
written on-disk content.  :func:`after_tool_details` returns the same reply as
a structured :class:`BridgeReply` (message + diagnostics list) and records the
latest diagnostics per target for :func:`get_last_diagnostics` (consumed by
Phase 4 verification/repair).  :func:`after_tool` keeps its ``str | None``
contract byte-identical for existing callers.
"""

from __future__ import annotations

import asyncio
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import orjson

from kimi_cli.utils.logging import logger

#: Per-message cap on text appended to a tool result (contract §5).
MAX_APPEND_CHARS = 4096

#: Default per-server JSON-RPC call timeout, seconds (contract §5).
DEFAULT_TIMEOUT = 5.0

#: Cap on structured diagnostics retained per server reply / cache entry.
MAX_DIAGNOSTICS = 100
_LAST_DIAGNOSTICS_MAX = 128


@dataclass(frozen=True, slots=True)
class BridgeDiagnostic:
    """One structured diagnostic returned by a session server (Phase 3 §2.4)."""

    path: str
    line: int = 0
    col: int = 0
    severity: str = "error"
    code: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }


@dataclass(slots=True)
class BridgeReply:
    """Human-readable message plus structured diagnostics from one method call."""

    message: str | None = None
    diagnostics: list[BridgeDiagnostic] = field(default_factory=list)


#: Latest post-write diagnostics per normalized target (Phase 4 verification/repair).
_last_diagnostics: OrderedDict[str, list[BridgeDiagnostic]] = OrderedDict()

#: Coalescing key: ``(cwd, tool_name, action, sorted normalised targets)``.
#: The tool/action are part of the key so a concurrent ``read`` and ``write`` on
#: the same file never share one response.
_CoalesceKey = tuple[str | None, str, str, tuple[str, ...]]

#: In-flight ``before_tool`` requests, keyed by target set (single-flight map).
#: Values are the shared tasks; an entry lives only while the RPC runs.
_inflight: dict[_CoalesceKey, asyncio.Task[str | None]] = {}


def _normalize_target(value: Any) -> str:
    """Best-effort normalisation used *only* for the coalescing key.

    The payload sent to the server keeps the caller's raw strings (contract
    §2); this helper just makes ``a\\b.py``, ``a/b.py`` and ``./a/b.py`` share
    one key. It never raises and never touches the wire payload.
    """
    try:
        text = str(value).strip()
    except Exception:
        return ""
    if not text:
        return ""
    text = text.replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    while text.startswith("./"):
        text = text[2:]
    if text in (".", ""):
        return ""
    if os.name == "nt":
        # Windows paths are case-insensitive, so ``C:/Work/A.py`` and
        # ``c:/work/a.py`` are the same target. Never folded on POSIX, where
        # they are genuinely different files.
        text = text.casefold()
    return text


def _normalize_cwd(cwd: str | None) -> str | None:
    """Same dedupe-only normalisation for the working directory."""
    try:
        if cwd is None:
            return None
        text = str(cwd).strip()
    except Exception:
        return None
    text = text.replace("\\", "/")
    while "//" in text:
        text = text.replace("//", "/")
    return text.casefold() if os.name == "nt" else text


def _coalesce_key(
    cwd: str | None,
    tool_name: str,
    action: str,
    path: str | None,
    paths: list[str] | None,
) -> _CoalesceKey:
    """Build the single-flight key for one ``before_tool`` request."""
    targets: list[str] = []
    if paths:
        for item in paths:
            targets.append(_normalize_target(item))
    elif path is not None:
        targets.append(_normalize_target(path))
    cwd_key = _normalize_cwd(cwd)
    return cwd_key, tool_name, action, tuple(sorted({t for t in targets if t}))


def _forget(key: _CoalesceKey, task: asyncio.Task[str | None]) -> None:
    """Drop a settled entry (never evict a newer task registered under the key)."""
    if _inflight.get(key) is task:
        _inflight.pop(key, None)
    # Always consume the exception slot: the shared task's result is delivered
    # through ``_join``, and an unretrieved exception would be logged as noise.
    if not task.cancelled():
        task.exception()


async def _join(task: asyncio.Task[str | None]) -> str | None:
    """Await a shared request; caller cancellation must not cancel it for others."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("session bridge: shared before_tool result failed", exc_info=True)
        return None


def _reset_inflight_for_tests() -> None:
    """Clear the single-flight map (tests only)."""
    _inflight.clear()


async def before_tool(
    tool_name: str,
    action: str,
    *,
    path: str | None = None,
    paths: list[str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str | None:
    """Query live session servers before a tool call; return joined info or None.

    The request payload always carries all five keys ``{tool, action, path,
    paths, cwd}`` (``null`` when unset); ``path`` is the primary/first target
    and ``paths`` is the full list only when there are several targets.

    Concurrent calls targeting the same file(s) share a single in-flight RPC
    (see the module docstring): the request that starts first runs, later ones
    with the same ``(cwd, targets)`` key join it and receive the same reply.

    Never raises: any exception is logged and reported as ``None`` so the
    tool proceeds exactly as if no server existed.
    """
    try:
        key = _coalesce_key(cwd, tool_name, action, path, paths)
        existing = _inflight.get(key)
        if existing is not None and not existing.done():
            try:
                same_loop = existing.get_loop() is asyncio.get_running_loop()
            except Exception:
                same_loop = False
            if same_loop:
                logger.debug(
                    "session bridge: joining in-flight before_tool for {key}",
                    key=key,
                )
                return await _join(existing)
        task = asyncio.ensure_future(
            _query_all(
                "before_tool",
                tool_name,
                action,
                path=path,
                paths=paths,
                cwd=cwd,
                timeout=timeout,
            )
        )
        _inflight[key] = task
        task.add_done_callback(lambda done, k=key: _forget(k, done))
        return await _join(task)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("session bridge: coalescing wrapper failed", exc_info=True)
    return await _query_all(
        "before_tool", tool_name, action, path=path, paths=paths, cwd=cwd, timeout=timeout
    )


async def after_tool(
    tool_name: str,
    action: str,
    *,
    path: str | None = None,
    paths: list[str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str | None:
    """Query live session servers after a tool call executed (``after_tool`` RPC).

    Used right after an atomic write/edit succeeds so the server can diagnose
    the **newly written** on-disk content (e.g. a syntax error introduced by the
    edit) and return it as ``path:line:col: message``. Each post-write check is
    sent fresh (never coalesced): it must reflect this write.

    Legacy servers that do not implement ``after_tool`` answer JSON-RPC
    ``-32601 Method not found``; that is ignored gracefully. Never raises.
    """
    reply = await after_tool_details(
        tool_name,
        action,
        path=path,
        paths=paths,
        cwd=cwd,
        timeout=timeout,
    )
    return reply.message if reply is not None else None


async def after_tool_details(
    tool_name: str,
    action: str,
    *,
    path: str | None = None,
    paths: list[str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> BridgeReply | None:
    """Structured variant of :func:`after_tool` (message + diagnostics list).

    Returns ``None`` when no live server answered; a ``BridgeReply`` with
    ``message=None``/empty diagnostics means the server answered "clean".
    Also records the diagnostics per target path for
    :func:`get_last_diagnostics`. Never raises.
    """
    try:
        reply = await _query_all_replies(
            "after_tool",
            tool_name,
            action,
            path=path,
            paths=paths,
            cwd=cwd,
            timeout=timeout,
        )
        if reply is not None:
            targets: list[str] = []
            if paths:
                targets.extend(str(item) for item in paths if item is not None)
            if path is not None and path not in targets:
                targets.insert(0, path)
            _record_last_diagnostics(targets, cwd, reply.diagnostics)
        return reply
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("session bridge: after_tool_details wrapper failed", exc_info=True)
        return None


async def _query_all(
    method: str,
    tool_name: str,
    action: str,
    *,
    path: str | None = None,
    paths: list[str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str | None:
    """The actual (non-coalesced) query; never raises, returns joined info/None."""
    try:
        servers = _live_servers()
        if not servers:
            # Fast path: no qualifying server, no client, no socket.
            return None

        payload: dict[str, Any] = {
            "tool": tool_name,
            "action": action,
            "path": path,
            "paths": paths,
            "cwd": cwd,
        }
        messages: list[str] = []
        for srv in servers:
            info = await _query_server(srv, payload, timeout, method=method)
            if info:
                messages.append(info)
        if not messages:
            return None
        return "\n".join(messages)
    except Exception:
        # Catch-all: the bridge must never break a tool call.
        logger.debug("session bridge: %s failed for %s", method, tool_name, exc_info=True)
        return None


def _live_servers() -> list[Any]:
    """Snapshot the qualifying live session servers (empty on any failure)."""
    try:
        # NOTE: lazy inline import to avoid the circular dependency
        # (kimix → kimi_agent_sdk → kimi_cli); same pattern as
        # kimi_cli/soul/toolset.py. If the SDK is unavailable there are
        # no session servers either → no info.
        from kimi_agent_sdk._server_process import (  # fmt: skip
            get_live_server_processes,
        )
    except Exception:
        logger.debug("session bridge: SDK live-server registry import failed", exc_info=True)
        return []
    try:
        candidates = list(get_live_server_processes())
    except Exception:
        logger.debug("session bridge: registry snapshot failed", exc_info=True)
        return []
    servers: list[Any] = []
    for srv in candidates:
        try:
            if (
                srv.ready
                and srv.process is not None
                and srv.process.returncode is None
                and srv.network in ("tcp", "http")
            ):
                servers.append(srv)
        except Exception:
            # Malformed / partially initialized entry: skip, re-check is
            # per contract §4.
            continue
    return servers


async def _query_all_replies(
    method: str,
    tool_name: str,
    action: str,
    *,
    path: str | None = None,
    paths: list[str] | None = None,
    cwd: str | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> BridgeReply | None:
    """Structured multi-server query; ``None`` when no server replied."""
    try:
        servers = _live_servers()
        if not servers:
            return None
        payload: dict[str, Any] = {
            "tool": tool_name,
            "action": action,
            "path": path,
            "paths": paths,
            "cwd": cwd,
        }
        messages: list[str] = []
        diagnostics: list[BridgeDiagnostic] = []
        replied = False
        for srv in servers:
            reply = await _query_server_reply(srv, payload, timeout, method=method)
            if reply is None:
                continue
            replied = True
            if reply.message:
                messages.append(reply.message)
            diagnostics.extend(reply.diagnostics)
        if not replied:
            return None
        return BridgeReply(
            message="\n".join(messages) or None,
            diagnostics=diagnostics[:MAX_DIAGNOSTICS],
        )
    except Exception:
        logger.debug(
            "session bridge: %s structured query failed for %s",
            method,
            tool_name,
            exc_info=True,
        )
        return None


def merge_message(existing: str, info: str | None) -> str:
    """Append ``[server] <info>`` to a tool message (contract §6).

    ``info`` None/empty → ``existing`` returned byte-identical. An empty
    ``existing`` gets just the marker line; otherwise the block is separated
    by a blank line.
    """
    if not info:
        return existing
    if not existing:
        return f"[server] {info}"
    return f"{existing}\n\n[server] {info}"


async def _query_server(
    srv: Any,
    payload: dict[str, Any],
    timeout: float,
    *,
    method: str = "before_tool",
) -> str | None:
    """One RPC round trip against one server; None on any failure."""
    ok, result = await _call_server(srv, payload, timeout, method=method)
    if not ok:
        return None
    return _extract_message(result)


async def _query_server_reply(
    srv: Any,
    payload: dict[str, Any],
    timeout: float,
    *,
    method: str = "after_tool",
) -> BridgeReply | None:
    """Structured round trip: preserves ``message`` and ``diagnostics``."""
    ok, result = await _call_server(srv, payload, timeout, method=method)
    if not ok:
        return None
    return _extract_reply(result)


async def _call_server(
    srv: Any,
    payload: dict[str, Any],
    timeout: float,
    *,
    method: str = "before_tool",
) -> tuple[bool, Any]:
    """Execute one JSON-RPC call; returns ``(ok, result)`` and never raises."""
    # NOTE: lazy import — keeps this module importable without the app layer.
    from kimi_cli.session_server import JsonRpcClient

    client: JsonRpcClient | None = None
    result: Any = None
    ok = False
    try:
        if srv.network == "tcp":
            # wait_for bounds connect() too: an unreachable host must not hang
            # the tool beyond the agreed per-server budget.
            client = await asyncio.wait_for(
                JsonRpcClient.connect_tcp(srv.address, srv.port), timeout
            )
        else:
            client = await asyncio.wait_for(
                JsonRpcClient.connect_http(srv.address, srv.port), timeout
            )
        # Bound the *whole* round trip by ``timeout``: client.call's internal
        # per-read timeouts can stack up (e.g. a server dribbling stale
        # responses), so the nominal budget must be enforced here.
        result = await asyncio.wait_for(
            client.call(method, payload, timeout=timeout), timeout
        )
        ok = True
    except Exception as exc:
        if getattr(exc, "code", None) == -32601:
            # Legacy server without this method: silently skip (contract).
            logger.debug(
                "session bridge: server %s %s:%s does not implement %s",
                srv.network,
                srv.address,
                srv.port,
                method,
            )
            return False, None
        logger.debug(
            "session bridge: %s call to %s %s:%s failed",
            method,
            srv.network,
            srv.address,
            srv.port,
            exc_info=True,
        )
        return False, None
    finally:
        if client is not None:
            try:
                await client.close()
            except Exception:
                logger.debug("session bridge: client close failed", exc_info=True)
    return ok, result


def _extract_message(result: Any) -> str | None:
    """Contract §5 extraction: str as-is; dict → ``message``; else compact JSON.

    Whitespace-stripped, capped at MAX_APPEND_CHARS, empty/None → None.
    """
    if result is None:
        return None
    if isinstance(result, str):
        text = result
    elif isinstance(result, dict):
        message = result.get("message")
        text = message if isinstance(message, str) else _compact_json(result)
    else:
        text = _compact_json(result)
    text = text.strip()
    if not text:
        return None
    return text[:MAX_APPEND_CHARS]


def _coerce_diagnostics(raw: Any) -> list[BridgeDiagnostic]:
    """Validate/normalize the structured ``diagnostics`` array from a server."""
    if not isinstance(raw, list):
        return []
    out: list[BridgeDiagnostic] = []
    for item in raw[:MAX_DIAGNOSTICS]:
        if not isinstance(item, dict):
            continue
        path = item.get("path")
        if not isinstance(path, str) or not path:
            continue
        try:
            line = int(item.get("line") or 0)
        except (TypeError, ValueError):
            line = 0
        try:
            col = int(item.get("col") or 0)
        except (TypeError, ValueError):
            col = 0
        out.append(
            BridgeDiagnostic(
                path=path,
                line=line,
                col=col,
                severity=str(item.get("severity") or "error"),
                code=str(item.get("code") or ""),
                message=str(item.get("message") or ""),
            )
        )
    return out


def _extract_reply(result: Any) -> BridgeReply | None:
    """Contract §5 extraction preserving structured diagnostics."""
    if result is None:
        return None
    if isinstance(result, str):
        text = result.strip()
        return BridgeReply(message=text[:MAX_APPEND_CHARS] or None, diagnostics=[])
    if isinstance(result, dict):
        diagnostics = _coerce_diagnostics(result.get("diagnostics"))
        if "message" in result:
            raw_message = result.get("message")
            if isinstance(raw_message, str):
                text = raw_message.strip()
                message_text = text[:MAX_APPEND_CHARS] or None
            elif raw_message is None:
                message_text = None
            else:
                message_text = _compact_json(raw_message).strip()[:MAX_APPEND_CHARS] or None
            return BridgeReply(message=message_text, diagnostics=diagnostics)
        if diagnostics:
            # Server sent structured diagnostics without a display message:
            # synthesize the standard ``path:line:col: msg`` lines so the
            # human-readable string contract still carries the errors.
            synthesized = "\n".join(
                f"{diag.path}:{diag.line}:{diag.col}: {diag.message}"
                for diag in diagnostics
                if diag.message
            ).strip()
            return BridgeReply(
                message=synthesized[:MAX_APPEND_CHARS] or None,
                diagnostics=diagnostics,
            )
        compact = _compact_json(result).strip()
        if not compact:
            return None
        return BridgeReply(message=compact[:MAX_APPEND_CHARS], diagnostics=[])
    text = _compact_json(result).strip()
    if not text:
        return None
    return BridgeReply(message=text[:MAX_APPEND_CHARS], diagnostics=[])


def _diagnostic_key(path: str, cwd: str | None) -> str:
    target = _normalize_target(path)
    if not target:
        return ""
    cwd_norm = _normalize_cwd(cwd)
    try:
        absolute = os.path.isabs(path)
    except Exception:
        absolute = False
    if cwd_norm and not absolute:
        return f"{cwd_norm}|{target}"
    return target


def _record_last_diagnostics(
    targets: list[str], cwd: str | None, diagnostics: list[BridgeDiagnostic]
) -> None:
    """Store the latest post-write diagnostics per target (bounded LRU)."""
    for target in targets:
        key = _diagnostic_key(target, cwd)
        if not key:
            continue
        _last_diagnostics[key] = list(diagnostics)
        _last_diagnostics.move_to_end(key)
    while len(_last_diagnostics) > _LAST_DIAGNOSTICS_MAX:
        _last_diagnostics.popitem(last=False)


def get_last_diagnostics(
    path: str | None = None, *, cwd: str | None = None
) -> list[dict[str, Any]]:
    """Return the latest structured diagnostics recorded by ``after_tool_details``.

    With *path*, returns that target's latest list (empty when clean or unknown);
    with ``path=None``, returns every cached diagnostic flattened.
    """
    if path is None:
        out: list[dict[str, Any]] = []
        for entries in _last_diagnostics.values():
            out.extend(entry.to_dict() for entry in entries)
        return out
    key = _diagnostic_key(path, cwd)
    entries = _last_diagnostics.get(key)
    if entries is None:
        # Best-effort suffix match when the caller's spelling differs.
        target = _normalize_target(path)
        for cached_key, cached in reversed(_last_diagnostics.items()):
            if (
                cached_key == target
                or cached_key.endswith("/" + target)
                or cached_key.endswith("|" + target)
            ):
                entries = cached
                break
    if not entries:
        return []
    return [entry.to_dict() for entry in entries]


def clear_last_diagnostics() -> None:
    """Clear the post-write diagnostics cache (tests / context reset)."""
    _last_diagnostics.clear()


def _compact_json(value: Any) -> str:
    try:
        return orjson.dumps(value, default=str).decode("utf-8")
    except Exception:
        return str(value)
