"""Full session stream recorder for the middle-end (analyze mode).

Writes every observed LLM request (complete request JSON body), every translated
stream chunk emitted to the client, and the final assembled response (or error)
to per-session ``.jsonl`` files: ``<directory>/<session_id>.jsonl``.

Unlike the aggregate metrics report (which retains only ``max_requests`` request
summaries and truncates ``new_messages``), these ``.jsonl`` files are append-only
and lossless for offline session reconstruction and replay analysis.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, TextIO

import orjson


def safe_session_filename(session_id: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in str(session_id))
    return (cleaned[:120] or "anonymous") + ".jsonl"


class SessionStreamLogger:
    """Append-only per-session JSONL writer (thread-safe, failure-isolated)."""

    def __init__(self, directory: Path | str, *, max_open_files: int = 128) -> None:
        self.directory = Path(directory)
        self.max_open_files = max(8, int(max_open_files))
        self._lock = threading.RLock()
        self._files: OrderedDict[str, TextIO] = OrderedDict()
        self._req_info: dict[str, tuple[str, float, int]] = {}
        self._writes_since_flush = 0
        self.last_error: str | None = None

    @staticmethod
    def filename_for_session(session_id: str) -> str:
        return safe_session_filename(session_id)

    def _handle(self, session_id: str) -> TextIO:
        fname = safe_session_filename(session_id)
        fh = self._files.get(fname)
        if fh is None:
            self.directory.mkdir(parents=True, exist_ok=True)
            fh = open(self.directory / fname, "a", encoding="utf-8", newline="\n")
            self._files[fname] = fh
            while len(self._files) > self.max_open_files:
                _, old = self._files.popitem(last=False)
                try:
                    old.close()
                except Exception:
                    pass
        else:
            self._files.move_to_end(fname)
        return fh

    def _emit(self, session_id: str, record: dict[str, Any], *, flush: bool = False) -> None:
        fh = self._handle(session_id)
        fh.write(orjson.dumps(record).decode("utf-8") + "\n")
        self._writes_since_flush += 1
        if flush or self._writes_since_flush >= 64:
            fh.flush()
            self._writes_since_flush = 0

    def record_request(
        self,
        *,
        request_id: str,
        session_id: str,
        body: dict[str, Any],
        model: str,
        stream: bool,
        ts: float | None = None,
    ) -> None:
        try:
            now = time.time() if ts is None else ts
            with self._lock:
                self._req_info[request_id] = (session_id, time.monotonic(), 0)
                self._emit(
                    session_id,
                    {
                        "type": "request",
                        "ts": round(now, 6),
                        "request_id": request_id,
                        "session_id": session_id,
                        "model": model,
                        "stream": bool(stream),
                        "body": body,
                    },
                    flush=True,
                )
        except Exception as exc:
            self.last_error = str(exc)

    def record_chunk(self, *, request_id: str, chunk: Any, ts: float | None = None) -> None:
        try:
            now = time.time() if ts is None else ts
            with self._lock:
                info = self._req_info.get(request_id)
                if info is None:
                    return
                session_id, start_mono, count = info
                self._req_info[request_id] = (session_id, start_mono, count + 1)
                self._emit(
                    session_id,
                    {
                        "type": "chunk",
                        "ts": round(now, 6),
                        "request_id": request_id,
                        "session_id": session_id,
                        "chunk": chunk,
                    },
                )
        except Exception as exc:
            self.last_error = str(exc)

    def record_response(
        self,
        *,
        request_id: str,
        status: str = "ok",
        message: dict[str, Any] | None = None,
        usage: Any = None,
        finish_reason: str | None = None,
        provider: str | None = None,
        latency_ms: int | None = None,
        error_kind: str | None = None,
        error_status: int | None = None,
        ts: float | None = None,
    ) -> None:
        try:
            now = time.time() if ts is None else ts
            with self._lock:
                info = self._req_info.pop(request_id, None)
                if info is None:
                    return
                session_id, start_mono, chunks = info
                if latency_ms is None:
                    latency_ms = int((time.monotonic() - start_mono) * 1000)
                self._emit(
                    session_id,
                    {
                        "type": "response",
                        "status": status,
                        "ts": round(now, 6),
                        "request_id": request_id,
                        "session_id": session_id,
                        "provider": provider,
                        "latency_ms": latency_ms,
                        "finish_reason": finish_reason,
                        "usage": usage,
                        "message": message,
                        "error_kind": error_kind,
                        "error_status": error_status,
                        "stream_chunks": chunks,
                    },
                    flush=True,
                )
        except Exception as exc:
            self.last_error = str(exc)

    def flush(self) -> None:
        with self._lock:
            for fh in self._files.values():
                try:
                    fh.flush()
                except Exception:
                    pass

    def close(self) -> None:
        with self._lock:
            self.flush()
            for fh in self._files.values():
                try:
                    fh.close()
                except Exception:
                    pass
            self._files.clear()
            self._req_info.clear()
