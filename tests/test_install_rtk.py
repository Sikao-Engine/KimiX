"""Tests for resumable, retrying rtk downloads in scripts/install_rtk.py."""

from __future__ import annotations

import http.client
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import install_rtk  # noqa: E402

PAYLOAD = bytes((i * 37) % 256 for i in range(256 * 1024))


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(install_rtk.time, "sleep", lambda _s: None)


@pytest.fixture
def server():
    state = {
        "requests": [],
        "cut_first": None,  # bytes to send on first non-Range request
        "ignore_range": False,
        "status_first": None,  # e.g. 404 or 416
        "complete": False,  # if True, return 416 for any Range request
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            range_header = self.headers.get("Range")
            state["requests"].append(range_header)

            if len(state["requests"]) == 1 and state["status_first"] is not None:
                code = state["status_first"]
                self.send_response(code)
                if code == 416:
                    self.send_header("Content-Range", f"bytes */{len(PAYLOAD)}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            start = 0
            if range_header:
                start = int(range_header.removeprefix("bytes=").split("-", 1)[0])
                if state["complete"]:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{len(PAYLOAD)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if state["ignore_range"]:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(PAYLOAD)))
                    self.end_headers()
                    self.wfile.write(PAYLOAD)
                    return
                body = PAYLOAD[start:]
                self.send_response(206)
                self.send_header(
                    "Content-Range", f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"
                )
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD)))
            self.end_headers()
            cut = state["cut_first"]
            if cut is not None:
                state["cut_first"] = None
                self.wfile.write(PAYLOAD[:cut])
                self.wfile.flush()
                self.close_connection = True
                self.connection.close()
                return
            self.wfile.write(PAYLOAD)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/rtk.zip", state
    finally:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


def test_resumes_after_truncated_download(server, tmp_path):
    url, state = server
    state["cut_first"] = 100_000
    dest = tmp_path / "rtk.zip"

    install_rtk._download_file(url, dest, max_attempts=5)

    assert dest.read_bytes() == PAYLOAD
    assert state["requests"] == [None, "bytes=100000-"]


def test_resumes_after_incomplete_read_exception(monkeypatch, tmp_path):
    calls: list[dict[str, str]] = []
    cut = 50_000

    class FakeResponse:
        def __init__(self, status: int, body: bytes, fail: bool):
            self.status = status
            self.headers = {
                "Content-Length": str(len(body)),
            }
            self._body = body
            self._pos = 0
            self._fail = fail

        def getcode(self):
            return self.status

        def read(self, size: int) -> bytes:
            if self._pos >= len(self._body):
                if self._fail:
                    raise http.client.IncompleteRead(b"", len(self._body))
                return b""
            end = min(self._pos + size, len(self._body))
            chunk = self._body[self._pos : end]
            self._pos = end
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def fake_urlopen(req, timeout=0):
        headers = dict(req.header_items())
        calls.append(headers)
        range_value = headers.get("Range")
        if range_value is None:
            body = PAYLOAD[:cut]
            resp = FakeResponse(200, body, fail=True)
            resp.headers["Content-Length"] = str(len(PAYLOAD))
            return resp
        start = int(range_value.split("=")[1].split("-")[0])
        assert start == cut
        return FakeResponse(206, PAYLOAD[start:], fail=False)

    monkeypatch.setattr(install_rtk.urllib.request, "urlopen", fake_urlopen)
    dest = tmp_path / "rtk.zip"

    install_rtk._download_file("https://example.invalid/rtk.zip", dest, max_attempts=3)

    assert dest.read_bytes() == PAYLOAD
    assert calls[0].get("Range") is None
    assert calls[1]["Range"] == f"bytes={cut}-"


def test_restarts_cleanly_when_server_ignores_range(server, tmp_path):
    url, state = server
    state["ignore_range"] = True
    dest = tmp_path / "rtk.zip"
    dest.write_bytes(b"stale partial bytes")

    install_rtk._download_file(url, dest, max_attempts=3)

    assert dest.read_bytes() == PAYLOAD
    assert state["requests"] == [f"bytes={len(b'stale partial bytes')}-"]


def test_404_is_not_retried(server, tmp_path):
    url, state = server
    state["status_first"] = 404

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        install_rtk._download_file(url, tmp_path / "rtk.zip", max_attempts=5)

    assert exc_info.value.code == 404
    assert len(state["requests"]) == 1


def test_416_with_complete_local_file_succeeds(server, tmp_path):
    url, state = server
    state["complete"] = True
    dest = tmp_path / "rtk.zip"
    dest.write_bytes(PAYLOAD)

    install_rtk._download_file(url, dest, max_attempts=3)

    assert dest.read_bytes() == PAYLOAD
    assert state["requests"] == [f"bytes={len(PAYLOAD)}-"]


def test_416_with_stale_partial_restarts_from_scratch(server, tmp_path):
    url, state = server
    state["status_first"] = 416
    dest = tmp_path / "rtk.zip"
    dest.write_bytes(b"garbage")

    install_rtk._download_file(url, dest, max_attempts=3)

    assert dest.read_bytes() == PAYLOAD
    assert state["requests"] == ["bytes=7-", None]


def test_gives_up_after_max_attempts_and_install_rtk_returns_none(
    server, tmp_path, monkeypatch
):
    url, state = server
    state["cut_first"] = 10_000
    # Truncate every response, not just the first, to exhaust retries.
    original_once = install_rtk._download_once

    def always_short(u, dest, timeout):
        dest.write_bytes(PAYLOAD[:50_000])
        raise urllib.error.ContentTooShortError("incomplete", None)

    monkeypatch.setattr(install_rtk, "_download_once", always_short)
    with pytest.raises(urllib.error.ContentTooShortError):
        install_rtk._download_file(url, tmp_path / "rtk.zip", max_attempts=4)

    monkeypatch.setattr(install_rtk, "_download_once", original_once)
    monkeypatch.setattr(install_rtk, "_detect_target", lambda: "x86_64-pc-windows-msvc")
    monkeypatch.setattr(install_rtk, "_rtk_binary_name", lambda: "rtk.exe")
    monkeypatch.setattr(install_rtk.shutil, "which", lambda _name: None)
    monkeypatch.setattr(install_rtk, "_ensure_in_user_path", lambda _dir: None)

    def fail_download(u, dest, **kwargs):
        raise urllib.error.URLError("network down")

    monkeypatch.setattr(install_rtk, "_download_file", fail_download)
    assert install_rtk.install_rtk(install_dir=tmp_path / "bin") is None
