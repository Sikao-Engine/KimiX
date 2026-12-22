"""Async stdio JSON-RPC 2.0 LSP client with Content-Length framing (Phase 3 §2.4).

Design goals:

* **Lazy, per-language server discovery.**  No LSP process is spawned until a
  query targets a file of that language.  Candidate servers are resolved with
  ``shutil.which`` on every supported platform:

  - Python: ``pyright-langserver --stdio`` / ``basedpyright-langserver --stdio`` / ``pylsp``
  - TypeScript/JavaScript: ``typescript-language-server --stdio``
  - C/C++: ``clangd``
  - Rust: ``rust-analyzer``
  - Go: ``gopls``

* **Bounded request timeouts.**  Every JSON-RPC request is bounded (default
  5 s); a slow or broken server can never hang a tool call.  The public
  manager methods are completely failure-isolated: unavailable servers,
  crashes, timeouts and protocol errors all degrade to ``None`` so callers can
  fall back to :mod:`kimi_cli.lsp.fallback`.

* **Never blocks the event loop.**  Subprocess I/O is awaited natively with
  asyncio streams; no blocking ``subprocess.run`` lives in this module.

* **Clean shutdown.**  Idle servers are closed after ``idle_timeout`` seconds,
  :meth:`LspClientManager.close` shuts down every live server, and an
  ``atexit`` hook terminates any leftover child process.

Public positions are **1-based** (``line``, ``col``) to match diagnostics,
``path:line:col`` strings and the fallback engine; conversion to/from LSP's
0-based ``Position`` happens at the wire boundary.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import os
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import orjson

from kimi_cli.utils.logging import logger

#: Default per-request timeout (seconds) per Phase 3 §2.4.
DEFAULT_REQUEST_TIMEOUT = 5.0

#: Default idle shutdown timeout (seconds) for an unused language server.
DEFAULT_IDLE_TIMEOUT = 120.0

#: Maximum accepted framed message size (16 MiB) — guards against garbage.
_MAX_MESSAGE_BYTES = 16 * 1024 * 1024

#: Max diagnostics accepted from a single publishDiagnostics notification.
_MAX_DIAGNOSTICS = 200


# ── public data models ───────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class LspLocation:
    """One source location (1-based line/col, absolute path)."""

    path: str
    line: int
    col: int
    end_line: int = 0
    end_col: int = 0
    symbol: str = ""
    kind: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "path": self.path,
            "line": self.line,
            "col": self.col,
        }
        if self.end_line:
            payload["end_line"] = self.end_line
        if self.end_col:
            payload["end_col"] = self.end_col
        if self.symbol:
            payload["symbol"] = self.symbol
        if self.kind:
            payload["kind"] = self.kind
        return payload

    def format(self) -> str:
        label = self.path
        if self.symbol:
            label = f"{label} ({self.symbol})"
        return f"{label}:{self.line}:{self.col}"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    """One structured diagnostic (shared by LSP and fallback engines)."""

    path: str
    line: int
    col: int
    severity: str = "error"
    code: str = ""
    message: str = ""
    end_line: int = 0
    end_col: int = 0
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
        }

    def format(self) -> str:
        code = f" [{self.code}]" if self.code else ""
        return f"{self.path}:{self.line}:{self.col}:{code} {self.message}"


@dataclass(frozen=True, slots=True)
class LspHover:
    """Hover/type information for a symbol."""

    contents: str
    path: str = ""
    line: int = 0
    col: int = 0
    symbol: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "contents": self.contents,
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "symbol": self.symbol,
        }


@dataclass(frozen=True, slots=True)
class WorkspaceSymbol:
    """One workspace symbol search hit."""

    name: str
    kind: str
    path: str
    line: int
    col: int
    container: str = ""
    full_name: str = ""
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "path": self.path,
            "line": self.line,
            "col": self.col,
            "container": self.container,
            "full_name": self.full_name,
            "score": self.score,
        }

    def format(self) -> str:
        name = self.full_name or self.name
        return f"{self.path}:{self.line}:{self.col} {self.kind} {name}"


# ── protocol helpers ─────────────────────────────────────────────────────────


class LspError(RuntimeError):
    """Base class for LSP transport/protocol failures."""


class LspUnavailable(LspError):
    """The server process is not running or could not be spawned."""


class LspTimeoutError(LspError):
    """A request exceeded its bounded timeout."""


class LspResponseError(LspError):
    """The server returned a JSON-RPC error object."""

    def __init__(self, code: int | None, message: str, data: Any = None) -> None:
        super().__init__(f"LSP error {code}: {message}")
        self.code = code
        self.message = message
        self.data = data


def encode_lsp_message(payload: Mapping[str, Any]) -> bytes:
    """Frame *payload* as a ``Content-Length`` LSP message."""
    body = orjson.dumps(dict(payload))
    header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
    return header + body


async def read_lsp_message(stream: asyncio.StreamReader) -> dict[str, Any] | None:
    """Read one framed LSP JSON-RPC message; ``None`` on EOF/malformed frame."""
    headers: dict[str, str] = {}
    while True:
        try:
            line = await stream.readline()
        except (ConnectionError, asyncio.IncompleteReadError):
            return None
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            if headers:
                break
            continue
        text = line.decode("latin-1", "replace").strip()
        if not text:
            if headers:
                break
            continue
        key, sep, value = text.partition(":")
        if sep:
            headers[key.strip().lower()] = value.strip()
    raw_length = headers.get("content-length")
    if raw_length is None:
        return None
    try:
        length = int(raw_length)
    except ValueError:
        return None
    if length <= 0 or length > _MAX_MESSAGE_BYTES:
        return None
    try:
        body = await stream.readexactly(length)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None
    try:
        msg = orjson.loads(body)
    except Exception:
        return None
    return msg if isinstance(msg, dict) else None


def path_to_uri(path: str | Path) -> str:
    """Return a ``file://`` URI for *path* (absolute, resolved)."""
    return Path(str(path)).resolve().as_uri()


def uri_to_path(uri: str) -> Path:
    """Convert a ``file://`` URI back to a local :class:`Path`."""
    if not uri.startswith("file:"):
        return Path(uri)
    parsed = urlparse(uri)
    raw_path = unquote(parsed.path)
    if os.name == "nt":
        if parsed.netloc:
            raw_path = f"//{parsed.netloc}{raw_path}"
        elif len(raw_path) > 2 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
    return Path(raw_path)


# ── language detection / server discovery ────────────────────────────────────

#: Candidate servers per language (argv prefix; resolved via ``shutil.which``).
SERVER_CANDIDATES: dict[str, tuple[tuple[str, ...], ...]] = {
    "python": (
        ("pyright-langserver", "--stdio"),
        ("basedpyright-langserver", "--stdio"),
        ("pylsp",),
    ),
    "typescript": (("typescript-language-server", "--stdio"),),
    "javascript": (("typescript-language-server", "--stdio"),),
    "c": (("clangd",),),
    "cpp": (("clangd",),),
    "rust": (("rust-analyzer",),),
    "go": (("gopls",),),
}

_LANGUAGE_BY_SUFFIX: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".rs": "rust",
    ".go": "go",
}

#: LSP ``languageId`` per detected language.
LANGUAGE_IDS: dict[str, str] = {
    "python": "python",
    "typescript": "typescript",
    "javascript": "javascript",
    "c": "c",
    "cpp": "cpp",
    "rust": "rust",
    "go": "go",
}


def detect_language(path: str | Path) -> str | None:
    """Detect the LSP language for *path* by extension (``None`` if unsupported)."""
    return _LANGUAGE_BY_SUFFIX.get(Path(str(path)).suffix.lower())


def _prepare_argv(argv: Sequence[str]) -> list[str] | None:
    """Resolve *argv[0]* and adapt Windows ``.cmd``/``.bat`` shims.

    ``asyncio.create_subprocess_exec`` cannot execute a batch shim directly on
    Windows (``CreateProcess`` only understands PE binaries), so a ``.cmd``
    shim is invoked through ``cmd.exe /d /s /c`` with a single properly quoted
    command line.  Returns ``None`` when the executable cannot be found.
    """
    if not argv:
        return None
    first = str(argv[0])
    resolved = first if Path(first).is_file() else shutil.which(first)
    if not resolved:
        return None
    rest = [str(a) for a in argv[1:]]
    if os.name == "nt" and Path(resolved).suffix.lower() in {".cmd", ".bat"}:
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        command_line = subprocess.list2cmdline([resolved, *rest])
        return [comspec, "/d", "/s", "/c", command_line]
    return [resolved, *rest]


def _server_env() -> dict[str, str]:
    """Build a UTF-8, unbuffered, non-interactive child environment."""
    env = dict(os.environ)
    env.setdefault("SYSTEMROOT", os.environ.get("SYSTEMROOT", ""))
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # Python 3.7+: force UTF-8 mode for Python-based servers (pyright/pylsp).
    env.setdefault("PYTHONUTF8", "1")
    env["NO_COLOR"] = "1"
    return env


def discover_server_commands(
    language: str,
    overrides: Mapping[str, Sequence[Sequence[str]]] | None = None,
) -> list[list[str]]:
    """Return runnable argv lists for *language* on this machine.

    *overrides* maps language → candidate argv prefixes (used by tests with a
    mock stdio server); otherwise :data:`SERVER_CANDIDATES` is probed with
    ``shutil.which``.  An empty list means no server is installed.
    """
    candidates: Sequence[Sequence[str]]
    if overrides is not None:
        # Explicit override map is authoritative: a language absent from the
        # map (or mapped to an empty list) means "no server" — tests can thus
        # force a deterministic zero-LSP environment.
        candidates = overrides.get(language, ())
    else:
        candidates = SERVER_CANDIDATES.get(language, ())
    found: list[list[str]] = []
    for candidate in candidates:
        if not candidate:
            continue
        argv = [str(a) for a in candidate]
        first = argv[0]
        resolved = first if Path(first).is_file() else shutil.which(first)
        if not resolved:
            continue
        found.append([resolved, *argv[1:]])
    return found


# ── LspClient ────────────────────────────────────────────────────────────────

#: Live clients for the synchronous atexit cleanup hook.
_LIVE_CLIENTS: set[LspClient] = set()
_ATEXIT_REGISTERED = False


def _shutdown_live_clients() -> None:
    """Best-effort synchronous process teardown at interpreter exit."""
    for client in list(_LIVE_CLIENTS):
        try:
            client.terminate_now()
        except Exception:
            pass
    _LIVE_CLIENTS.clear()


def _ensure_atexit() -> None:
    global _ATEXIT_REGISTERED
    if not _ATEXIT_REGISTERED:
        _ATEXIT_REGISTERED = True
        atexit.register(_shutdown_live_clients)


def _severity_name(code: Any) -> str:
    try:
        number = int(code)
    except (TypeError, ValueError):
        return "error"
    return {1: "error", 2: "warning", 3: "information", 4: "hint"}.get(number, "error")


_SYMBOL_KINDS: dict[int, str] = {
    1: "file",
    2: "module",
    3: "namespace",
    4: "package",
    5: "class",
    6: "method",
    7: "property",
    8: "field",
    9: "constructor",
    10: "enum",
    11: "interface",
    12: "function",
    13: "variable",
    14: "constant",
    15: "string",
    16: "number",
    17: "boolean",
    18: "array",
    19: "object",
    20: "key",
    21: "null",
    22: "enum_member",
    23: "struct",
    24: "event",
    25: "operator",
    26: "type_parameter",
}


def _symbol_kind_name(kind: Any) -> str:
    try:
        return _SYMBOL_KINDS.get(int(kind), "symbol")
    except (TypeError, ValueError):
        return "symbol"


def _pos_to_lsp(line: int | None, col: int | None) -> dict[str, int]:
    """Convert 1-based public position to LSP's 0-based ``Position``."""
    lsp_line = max(0, int(line or 1) - 1)
    lsp_char = max(0, int(col or 1) - 1)
    return {"line": lsp_line, "character": lsp_char}


class LspClient:
    """One live stdio language server speaking JSON-RPC 2.0."""

    def __init__(
        self,
        language: str,
        argv: Sequence[str],
        work_dir: str | Path,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
    ) -> None:
        self.language = language
        self.argv = [str(a) for a in argv]
        self.work_dir = Path(str(work_dir)).resolve()
        self.timeout = float(timeout)
        self.last_used = time.monotonic()
        self.last_error: str = ""
        self.capabilities: dict[str, Any] = {}

        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._next_id = 1
        self._write_lock = asyncio.Lock()
        self._closed = False
        self._closing = False
        self._diagnostics: dict[str, list[dict[str, Any]]] = {}
        self._diag_events: dict[str, asyncio.Event] = {}
        self._open_versions: dict[str, int] = {}
        self._root_uri = path_to_uri(self.work_dir)

    # ── lifecycle ────────────────────────────────────────────────────────

    @property
    def running(self) -> bool:
        proc = self._proc
        return (
            not self._closed
            and proc is not None
            and proc.returncode is None
        )

    async def start(self, *, startup_timeout: float | None = None) -> bool:
        """Spawn the server and perform the LSP ``initialize`` handshake.

        Never raises; returns ``True`` when the server is initialized and ready.
        """
        if self.running:
            return True
        if self._closed:
            self._closed = False
        argv = _prepare_argv(self.argv)
        if argv is None:
            self.last_error = f"executable not found: {self.argv[:1]}"
            return False
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": str(self.work_dir),
            "env": _server_env(),
            "limit": 8 * 1024 * 1024,
        }
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if creationflags:
                kwargs["creationflags"] = creationflags
        try:
            self._proc = await asyncio.create_subprocess_exec(*argv, **kwargs)
        except Exception as exc:  # FileNotFoundError, PermissionError, OSError...
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.debug("lsp: spawn failed for {lang}: {err}", lang=self.language, err=self.last_error)
            return False
        _ensure_atexit()
        _LIVE_CLIENTS.add(self)
        self._reader_task = asyncio.create_task(
            self._read_loop(), name=f"lsp-reader-{self.language}"
        )
        self._stderr_task = asyncio.create_task(
            self._drain_stderr(), name=f"lsp-stderr-{self.language}"
        )
        try:
            ok = await self._initialize(startup_timeout)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            ok = False
        if not ok:
            await self.close()
            return False
        return True

    async def _initialize(self, startup_timeout: float | None) -> bool:
        root_name = self.work_dir.name or "workspace"
        params = {
            "processId": os.getpid(),
            "clientInfo": {"name": "kimi-cli", "version": "1.0"},
            "rootUri": self._root_uri,
            "rootPath": str(self.work_dir),
            "workspaceFolders": [{"uri": self._root_uri, "name": root_name}],
            "capabilities": {
                "textDocument": {
                    "synchronization": {"dynamicRegistration": False, "didSave": True},
                    "publishDiagnostics": {"relatedInformation": False},
                    "definition": {"linkSupport": True},
                    "references": {"dynamicRegistration": False},
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "documentSymbol": {"hierarchicalDocumentSymbolSupport": True},
                    "callHierarchy": {"dynamicRegistration": False},
                },
                "workspace": {
                    "symbol": {"dynamicRegistration": False},
                    "configuration": True,
                    "workspaceFolders": True,
                },
                "window": {"workDoneProgress": True},
            },
        }
        timeout = self.timeout if startup_timeout is None else float(startup_timeout)
        try:
            result = await self.request("initialize", params, timeout=timeout)
        except Exception as exc:
            self.last_error = f"initialize failed: {type(exc).__name__}: {exc}"
            return False
        if isinstance(result, dict):
            caps = result.get("capabilities")
            if isinstance(caps, dict):
                self.capabilities = caps
        with contextlib.suppress(Exception):
            await self.notify("initialized", {})
        return True

    def terminate_now(self) -> None:
        """Synchronously terminate the child process (atexit / hard cleanup)."""
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.returncode is None:
                proc.terminate()
        except Exception:
            pass
        with contextlib.suppress(Exception):
            if proc.stdin is not None:
                proc.stdin.close()

    async def close(self) -> None:
        """Gracefully shut down the server, then force-terminate if needed."""
        proc = self._proc
        if self._closing and proc is None:
            return
        self._closing = True
        try:
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(Exception):
                    await self.request("shutdown", None, timeout=0.5)
                with contextlib.suppress(Exception):
                    await self.notify("exit", None)
        finally:
            self._closed = True
            if proc is not None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except Exception:
                    pass
            for task in (self._reader_task, self._stderr_task):
                if task is not None and not task.done():
                    task.cancel()
            if proc is not None and proc.returncode is None:
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.5)
                except (TimeoutError, asyncio.TimeoutError):
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
            for task in (self._reader_task, self._stderr_task):
                if task is not None and not task.done():
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            # On Windows ProactorEventLoop, explicitly close the subprocess
            # transport after the process has exited so its pipe transports are
            # not garbage-collected after the event loop closes.
            if proc is not None:
                transport = getattr(proc, "_transport", None)
                if transport is not None:
                    with contextlib.suppress(Exception):
                        transport.close()
            self._fail_pending(LspUnavailable("client closed"))
            self._proc = None
            self._reader_task = None
            self._stderr_task = None
            _LIVE_CLIENTS.discard(self)

    # ── transport ────────────────────────────────────────────────────────

    async def _send(self, payload: Mapping[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.returncode is not None:
            raise LspUnavailable("server process is not running")
        data = encode_lsp_message(payload)
        async with self._write_lock:
            try:
                proc.stdin.write(data)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionError, AttributeError, RuntimeError) as exc:
                raise LspUnavailable(f"write failed: {exc}") from exc

    async def notify(self, method: str, params: Any = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._send(msg)

    async def request(
        self,
        method: str,
        params: Any = None,
        *,
        timeout: float | None = None,
    ) -> Any:
        """Send a JSON-RPC request and await its bounded response."""
        if self._closed:
            raise LspUnavailable("client is closed")
        proc = self._proc
        if proc is None or proc.returncode is not None:
            raise LspUnavailable("server process is not running")
        req_id = self._next_id
        self._next_id += 1
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._pending[req_id] = future
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._send(msg)
            effective = self.timeout if timeout is None else float(timeout)
            if effective > 0:
                try:
                    return await asyncio.wait_for(future, timeout=effective)
                except (TimeoutError, asyncio.TimeoutError):
                    raise LspTimeoutError(
                        f"{method} timed out after {effective:.2f}s"
                    ) from None
            return await future
        finally:
            self._pending.pop(req_id, None)

    def _fail_pending(self, exc: BaseException) -> None:
        pending = list(self._pending.values())
        self._pending.clear()
        for future in pending:
            if not future.done():
                future.set_exception(exc)

    async def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                msg = await read_lsp_message(proc.stdout)
                if msg is None:
                    break
                await self._dispatch_message(msg)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("lsp: reader loop failed for {lang}", lang=self.language, exc_info=True)
        finally:
            self._fail_pending(LspUnavailable("server closed the connection"))

    async def _drain_stderr(self) -> None:
        proc = self._proc
        if proc is None or proc.stderr is None:
            return
        try:
            while True:
                chunk = await proc.stderr.read(4096)
                if not chunk:
                    break
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def _dispatch_message(self, msg: dict[str, Any]) -> None:
        if "id" in msg and ("result" in msg or "error" in msg):
            req_id = msg.get("id")
            future = self._pending.pop(req_id, None) if isinstance(req_id, int) else None
            if future is None:
                return
            if future.done():
                return
            if "error" in msg and isinstance(msg.get("error"), dict):
                err = msg["error"]
                future.set_exception(
                    LspResponseError(
                        err.get("code"), str(err.get("message", "LSP error")), err.get("data")
                    )
                )
            else:
                future.set_result(msg.get("result"))
            return
        method = msg.get("method")
        if not isinstance(method, str):
            return
        if "id" in msg:
            # Server → client request: answer minimally so the server never stalls.
            req_id = msg.get("id")
            result: Any = None
            if method == "workspace/configuration":
                params = msg.get("params")
                items = params.get("items") if isinstance(params, dict) else None
                result = [None] * (len(items) if isinstance(items, list) else 0)
            elif method == "workspace/workspaceFolders":
                result = [
                    {"uri": self._root_uri, "name": self.work_dir.name or "workspace"}
                ]
            with contextlib.suppress(Exception):
                await self._send({"jsonrpc": "2.0", "id": req_id, "result": result})
            return
        if method == "textDocument/publishDiagnostics":
            params = msg.get("params")
            if isinstance(params, dict):
                uri = params.get("uri")
                raw = params.get("diagnostics")
                if isinstance(uri, str) and isinstance(raw, list):
                    self._diagnostics[uri] = raw[:_MAX_DIAGNOSTICS]
                    event = self._diag_events.get(uri)
                    if event is not None:
                        event.set()

    # ── document sync ────────────────────────────────────────────────────

    def _language_id(self) -> str:
        return LANGUAGE_IDS.get(self.language, self.language)

    async def ensure_document_open(self, path: Path, text: str | None = None) -> str:
        """Open/refresh *path* in the server; return its URI."""
        path = path.resolve()
        uri = path_to_uri(path)
        if text is None:
            text = path.read_text(encoding="utf-8", errors="replace")
        version = self._open_versions.get(uri)
        if version is None:
            self._open_versions[uri] = 1
            await self.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": self._language_id(),
                        "version": 1,
                        "text": text,
                    }
                },
            )
        else:
            new_version = version + 1
            self._open_versions[uri] = new_version
            await self.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": new_version},
                    "contentChanges": [{"text": text}],
                },
            )
        return uri

    # ── LSP queries ──────────────────────────────────────────────────────

    def _location_from_lsp(self, item: Any, *, symbol: str = "") -> LspLocation | None:
        if not isinstance(item, dict):
            return None
        # LocationLink: targetUri + targetSelectionRange / targetRange.
        # CallHierarchyItem: uri + selectionRange (the symbol name) + range.
        uri = item.get("targetUri") or item.get("uri")
        range_obj = (
            item.get("targetSelectionRange")
            or item.get("selectionRange")
            or item.get("targetRange")
            or item.get("range")
        )
        if not isinstance(uri, str) or not isinstance(range_obj, dict):
            return None
        try:
            path = str(uri_to_path(uri))
        except Exception:
            return None
        start = range_obj.get("start") if isinstance(range_obj.get("start"), dict) else {}
        end = range_obj.get("end") if isinstance(range_obj.get("end"), dict) else {}
        line = int(start.get("line", 0)) + 1
        col = int(start.get("character", 0)) + 1
        end_line = int(end.get("line", start.get("line", 0))) + 1
        end_col = int(end.get("character", start.get("character", 0))) + 1
        return LspLocation(
            path=path,
            line=line,
            col=col,
            end_line=end_line,
            end_col=end_col,
            symbol=symbol,
        )

    def _locations_from_result(self, result: Any, *, symbol: str = "") -> list[LspLocation]:
        items: list[Any]
        if result is None:
            return []
        if isinstance(result, list):
            items = result
        else:
            items = [result]
        out: list[LspLocation] = []
        seen: set[tuple[str, int, int]] = set()
        for item in items:
            loc = self._location_from_lsp(item, symbol=symbol)
            if loc is None:
                continue
            key = (loc.path, loc.line, loc.col)
            if key in seen:
                continue
            seen.add(key)
            out.append(loc)
        return out

    async def definition(self, path: str | Path, line: int, col: int) -> list[LspLocation] | None:
        try:
            path_obj = Path(str(path)).resolve()
            uri = await self.ensure_document_open(path_obj)
            result = await self.request(
                "textDocument/definition",
                {
                    "textDocument": {"uri": uri},
                    "position": _pos_to_lsp(line, col),
                },
            )
        except Exception:
            logger.debug("lsp: definition failed", exc_info=True)
            return None
        return self._locations_from_result(result)

    async def references(
        self,
        path: str | Path,
        line: int,
        col: int,
        *,
        include_declaration: bool = True,
    ) -> list[LspLocation] | None:
        try:
            path_obj = Path(str(path)).resolve()
            uri = await self.ensure_document_open(path_obj)
            result = await self.request(
                "textDocument/references",
                {
                    "textDocument": {"uri": uri},
                    "position": _pos_to_lsp(line, col),
                    "context": {"includeDeclaration": bool(include_declaration)},
                },
            )
        except Exception:
            logger.debug("lsp: references failed", exc_info=True)
            return None
        return self._locations_from_result(result)

    async def hover(self, path: str | Path, line: int, col: int) -> LspHover | None:
        try:
            path_obj = Path(str(path)).resolve()
            uri = await self.ensure_document_open(path_obj)
            result = await self.request(
                "textDocument/hover",
                {
                    "textDocument": {"uri": uri},
                    "position": _pos_to_lsp(line, col),
                },
            )
        except Exception:
            logger.debug("lsp: hover failed", exc_info=True)
            return None
        if not isinstance(result, dict):
            return None
        contents = result.get("contents")
        text = _normalize_hover_contents(contents)
        if not text.strip():
            return None
        return LspHover(contents=text[:4000], path=str(path_obj), line=int(line), col=int(col))

    async def diagnostics(
        self,
        path: str | Path,
        *,
        text: str | None = None,
        wait_timeout: float | None = None,
    ) -> list[Diagnostic] | None:
        """Open/patch *path* and wait for the server's ``publishDiagnostics``.

        Returns ``None`` when the server did not publish within the timeout
        (callers then fall back to the built-in checker instead of mistaking a
        timeout for "clean").
        """
        try:
            path_obj = Path(str(path)).resolve()
            uri = path_to_uri(path_obj)
            event = asyncio.Event()
            self._diag_events[uri] = event
            self._diagnostics.pop(uri, None)
            await self.ensure_document_open(path_obj, text)
            timeout = self.timeout if wait_timeout is None else float(wait_timeout)
            try:
                await asyncio.wait_for(event.wait(), timeout=max(0.1, timeout))
            except (TimeoutError, asyncio.TimeoutError):
                return None
            raw = self._diagnostics.get(uri, [])
        except Exception:
            logger.debug("lsp: diagnostics failed", exc_info=True)
            return None
        finally:
            with contextlib.suppress(Exception):
                self._diag_events.pop(path_to_uri(Path(str(path)).resolve()), None)
        out: list[Diagnostic] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            rng = item.get("range") if isinstance(item.get("range"), dict) else {}
            start = rng.get("start") if isinstance(rng.get("start"), dict) else {}
            end = rng.get("end") if isinstance(rng.get("end"), dict) else {}
            line = int(start.get("line", 0)) + 1
            col = int(start.get("character", 0)) + 1
            end_line = int(end.get("line", start.get("line", 0))) + 1
            end_col = int(end.get("character", start.get("character", 0))) + 1
            code = item.get("code")
            out.append(
                Diagnostic(
                    path=str(path_obj),
                    line=line,
                    col=col,
                    severity=_severity_name(item.get("severity", 1)),
                    code=str(code) if code is not None else "",
                    message=str(item.get("message", "")),
                    end_line=end_line,
                    end_col=end_col,
                    source=str(item.get("source", "") or ""),
                )
            )
        return out

    async def workspace_symbols(self, query: str) -> list[WorkspaceSymbol] | None:
        try:
            result = await self.request("workspace/symbol", {"query": query})
        except Exception:
            logger.debug("lsp: workspace/symbol failed", exc_info=True)
            return None
        if not isinstance(result, list):
            return []
        out: list[WorkspaceSymbol] = []
        for item in result:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", ""))
            location = item.get("location")
            loc = self._location_from_lsp(location, symbol=name)
            if loc is None:
                continue
            container = item.get("containerName")
            out.append(
                WorkspaceSymbol(
                    name=name,
                    kind=_symbol_kind_name(item.get("kind")),
                    path=loc.path,
                    line=loc.line,
                    col=loc.col,
                    container=str(container) if isinstance(container, str) else "",
                )
            )
        return out

    async def call_graph(
        self,
        path: str | Path,
        line: int,
        col: int,
        *,
        direction: str = "both",
        depth: int = 2,
    ) -> dict[str, Any] | None:
        """Resolve call hierarchy around a position (``None`` if unsupported)."""
        try:
            path_obj = Path(str(path)).resolve()
            uri = await self.ensure_document_open(path_obj)
            prepared = await self.request(
                "textDocument/prepareCallHierarchy",
                {"textDocument": {"uri": uri}, "position": _pos_to_lsp(line, col)},
            )
        except Exception:
            logger.debug("lsp: prepareCallHierarchy failed", exc_info=True)
            return None
        if not isinstance(prepared, list) or not prepared or not isinstance(prepared[0], dict):
            return None
        root_item = prepared[0]
        symbol_name = str(root_item.get("name", ""))
        definition = self._location_from_lsp(root_item, symbol=symbol_name)
        max_depth = max(1, min(int(depth or 1), 6))
        callers: list[dict[str, Any]] = []
        callees: list[dict[str, Any]] = []

        async def _walk(item: dict[str, Any], relation: str, max_hops: int) -> list[dict[str, Any]]:
            method = (
                "callHierarchy/incomingCalls"
                if relation == "caller"
                else "callHierarchy/outgoingCalls"
            )
            results: list[dict[str, Any]] = []
            frontier: list[tuple[Any, int]] = [(item, 1)]
            seen: set[tuple[str, int, int, int]] = set()
            while frontier:
                current, hop = frontier.pop(0)
                if hop > max_hops:
                    continue
                try:
                    calls = await self.request(method, {"item": current})
                except Exception:
                    break
                if not isinstance(calls, list):
                    continue
                for call in calls:
                    if not isinstance(call, dict):
                        continue
                    other = call.get("from") if relation == "caller" else call.get("to")
                    if not isinstance(other, dict):
                        continue
                    loc = self._location_from_lsp(other, symbol=str(other.get("name", "")))
                    if loc is None:
                        continue
                    key = (loc.path, loc.line, loc.col, hop)
                    if key in seen:
                        continue
                    seen.add(key)
                    ranges = call.get("fromRanges")
                    site: dict[str, Any] | None = None
                    if isinstance(ranges, list) and ranges and isinstance(ranges[0], dict):
                        start = ranges[0].get("start")
                        if isinstance(start, dict):
                            site = {
                                "path": str(path_obj)
                                if relation == "caller"
                                else loc.path,
                                "line": int(start.get("line", 0)) + 1,
                                "col": int(start.get("character", 0)) + 1,
                            }
                    entry: dict[str, Any] = {
                        "symbol": loc.symbol or str(other.get("name", "")),
                        "path": loc.path,
                        "line": loc.line,
                        "col": loc.col,
                        "hop": hop,
                    }
                    if site is not None:
                        entry["call_site"] = site
                    results.append(entry)
                    if hop < max_hops:
                        frontier.append((other, hop + 1))
            return results

        try:
            if direction in ("both", "callers"):
                callers = await _walk(root_item, "caller", max_depth)
            if direction in ("both", "callees"):
                callees = await _walk(root_item, "callee", max_depth)
        except Exception:
            return None
        return {
            "symbol": symbol_name,
            "direction": direction,
            "depth": max_depth,
            "definition": definition.to_dict() if definition is not None else None,
            "callers": callers,
            "callees": callees,
        }


def _normalize_hover_contents(contents: Any) -> str:
    """Flatten LSP hover ``contents`` (MarkedString | MarkupContent | array)."""
    if contents is None:
        return ""
    if isinstance(contents, str):
        return contents
    if isinstance(contents, dict):
        value = contents.get("value")
        if isinstance(value, str):
            return value
        return str(contents)
    if isinstance(contents, list):
        parts: list[str] = []
        for item in contents:
            text = _normalize_hover_contents(item)
            if text:
                parts.append(text)
        return "\n\n".join(parts)
    return str(contents)


# ── LspClientManager ─────────────────────────────────────────────────────────


class LspClientManager:
    """Lazily starts and caches one LSP client per language.

    All public query methods are failure-isolated: they return ``None`` when no
    server is installed, the server fails/times out, or the language is
    unsupported.  Callers use :class:`kimi_cli.lsp.fallback.FallbackIntelligence`
    as the zero-dependency fallback.
    """

    def __init__(
        self,
        work_dir: str | Path,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        startup_timeout: float | None = None,
        idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
        servers: Mapping[str, Sequence[Sequence[str]]] | None = None,
    ) -> None:
        self.work_dir = Path(str(work_dir)).resolve()
        self.timeout = float(timeout)
        self.startup_timeout = float(timeout if startup_timeout is None else startup_timeout)
        self.idle_timeout = float(idle_timeout)
        self._servers = servers
        self._clients: dict[str, LspClient] = {}
        self._failed: dict[str, float] = {}
        self._discovered: dict[str, list[list[str]]] = {}
        self._language_locks: dict[str, asyncio.Lock] = {}
        self._reaper_task: asyncio.Task[None] | None = None
        self._closed = False

    # ── discovery / lifecycle ────────────────────────────────────────────

    def available_commands(self, language: str) -> list[list[str]]:
        """Cached discovery result for *language* (argv lists)."""
        if language not in self._discovered:
            try:
                self._discovered[language] = discover_server_commands(
                    language, self._servers
                )
            except Exception:
                self._discovered[language] = []
        return list(self._discovered[language])

    def is_available(self, language: str) -> bool:
        return bool(self.available_commands(language))

    async def _get_client(self, language: str) -> LspClient | None:
        if self._closed:
            return None
        lock = self._language_locks.get(language)
        if lock is None:
            lock = asyncio.Lock()
            self._language_locks[language] = lock
        async with lock:
            return await self._get_client_locked(language)

    async def _get_client_locked(self, language: str) -> LspClient | None:
        client = self._clients.get(language)
        if client is not None:
            if client.running:
                client.last_used = time.monotonic()
                return client
            self._clients.pop(language, None)
            with contextlib.suppress(Exception):
                await client.close()
        failed_at = self._failed.get(language)
        now = time.monotonic()
        if failed_at is not None and now - failed_at < 30.0:
            return None
        commands = self.available_commands(language)
        if not commands:
            return None
        for argv in commands:
            candidate = LspClient(
                language,
                argv,
                self.work_dir,
                timeout=self.timeout,
            )
            try:
                ok = await candidate.start(startup_timeout=self.startup_timeout)
            except Exception:
                ok = False
            if ok:
                self._clients[language] = candidate
                self._failed.pop(language, None)
                self._ensure_reaper()
                return candidate
            with contextlib.suppress(Exception):
                await candidate.close()
        self._failed[language] = now
        return None

    def _ensure_reaper(self) -> None:
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        try:
            self._reaper_task = asyncio.create_task(
                self._reaper_loop(), name="lsp-idle-reaper"
            )
        except RuntimeError:
            self._reaper_task = None

    async def _reaper_loop(self) -> None:
        interval = min(max(self.idle_timeout / 2.0, 0.25), 30.0)
        try:
            while not self._closed:
                await asyncio.sleep(interval)
                await self.reap_idle()
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("lsp: idle reaper failed", exc_info=True)

    async def reap_idle(self) -> int:
        """Close clients idle longer than ``idle_timeout``; return closed count."""
        now = time.monotonic()
        closed = 0
        for language, client in list(self._clients.items()):
            if now - client.last_used >= self.idle_timeout:
                self._clients.pop(language, None)
                with contextlib.suppress(Exception):
                    await client.close()
                closed += 1
        return closed

    async def close(self) -> None:
        """Close every live client and stop the idle reaper."""
        self._closed = True
        task = self._reaper_task
        self._reaper_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        clients = list(self._clients.values())
        self._clients.clear()
        for client in clients:
            with contextlib.suppress(Exception):
                await client.close()

    def _touch(self, language: str) -> None:
        client = self._clients.get(language)
        if client is not None:
            client.last_used = time.monotonic()

    # ── queries (never raise) ────────────────────────────────────────────

    async def _run(self, language: str | None, coro_factory: Any, *, timeout: float | None = None) -> Any:
        if not language:
            return None
        try:
            client = await self._get_client(language)
            if client is None:
                return None
            budget = (self.timeout if timeout is None else float(timeout)) + 1.0
            result = await asyncio.wait_for(coro_factory(client), timeout=budget)
            client.last_used = time.monotonic()
            return result
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug(
                "lsp: query failed for {lang}", lang=language, exc_info=True
            )
            return None

    async def definition(
        self, path: str | Path, line: int, col: int
    ) -> list[LspLocation] | None:
        language = detect_language(path)
        return await self._run(
            language, lambda c: c.definition(path, line, col)
        )

    async def references(
        self,
        path: str | Path,
        line: int,
        col: int,
        *,
        include_declaration: bool = True,
    ) -> list[LspLocation] | None:
        language = detect_language(path)
        return await self._run(
            language,
            lambda c: c.references(
                path, line, col, include_declaration=include_declaration
            ),
        )

    async def hover(self, path: str | Path, line: int, col: int) -> LspHover | None:
        language = detect_language(path)
        return await self._run(language, lambda c: c.hover(path, line, col))

    async def diagnostics(
        self,
        path: str | Path,
        *,
        text: str | None = None,
        timeout: float | None = None,
    ) -> list[Diagnostic] | None:
        language = detect_language(path)
        if not language:
            return None
        budget = self.timeout if timeout is None else float(timeout)
        return await self._run(
            language,
            lambda c: c.diagnostics(path, text=text, wait_timeout=budget),
            timeout=budget,
        )

    async def workspace_symbols(self, query: str) -> list[WorkspaceSymbol] | None:
        # Workspace symbol queries are language-agnostic; prefer the language
        # most likely to own the workspace (Python first, then the rest).
        for language in ("python", "typescript", "javascript", "rust", "go", "cpp", "c"):
            if not self.is_available(language):
                continue
            result = await self._run(
                language, lambda c: c.workspace_symbols(query)
            )
            if result is not None:
                return result
        return None

    async def call_graph(
        self,
        path: str | Path,
        line: int,
        col: int,
        *,
        direction: str = "both",
        depth: int = 2,
    ) -> dict[str, Any] | None:
        language = detect_language(path)
        return await self._run(
            language,
            lambda c: c.call_graph(
                path, line, col, direction=direction, depth=depth
            ),
        )


def cleanup_live_clients() -> None:
    """Public hook for tests/teardown: terminate any leftover LSP processes."""
    _shutdown_live_clients()


__all__ = [
    "DEFAULT_IDLE_TIMEOUT",
    "DEFAULT_REQUEST_TIMEOUT",
    "LANGUAGE_IDS",
    "SERVER_CANDIDATES",
    "Diagnostic",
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
    "path_to_uri",
    "read_lsp_message",
    "uri_to_path",
]
