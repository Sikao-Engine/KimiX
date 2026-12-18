"""Behavior-equivalence gate for the FS kernel (kimix_native.fs).

Compares kimi_cli.utils.io atomic writes and kaos.local write leaves in native
FS mode vs the pure-Python fallback (KIMIX_NATIVE_FS=0): resulting bytes,
directory entries (no .tmp leftovers), POSIX mode preservation, return values,
encoding failure before touch, missing-parent / target-is-directory exception
classes, append via the shim, and the no-double-write contract (a post-start
native OSError propagates and the Python body is never entered).
"""

from __future__ import annotations

import asyncio
import errno
import os
import stat
import sys
from pathlib import Path

import pytest
from kimi_cli.native_loader import NATIVE_AVAILABLE

_REPO = Path(__file__).resolve().parents[2]
_BIN = _REPO / "bin"
_NATIVE_FILE = "runtime_py.pyd" if sys.platform == "win32" else "runtime_py.so"

pytestmark = pytest.mark.skipif(
    not (_BIN / _NATIVE_FILE).is_file(),
    reason="native runtime not staged — run 'python tools\\sync_native.py' first",
)

if str(_BIN) not in sys.path:
    sys.path.insert(0, str(_BIN))


def _fs_shim():
    import kimix_native.fs as fs

    return fs


def _native_fs_ready() -> bool:
    if not NATIVE_AVAILABLE:
        return False
    try:
        return bool(_fs_shim().native_active())
    except Exception:
        return False


def _entries(d: Path) -> list[str]:
    return sorted(p.name for p in d.iterdir())


def _run_io_scenario(base: Path) -> dict:
    from kimi_cli.utils import io

    d = base / "io"
    d.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    p = d / "f.bin"
    log["write_ret"] = io.atomic_write_bytes(p, b"alpha")
    log["create"] = p.read_bytes()
    log["create_entries"] = _entries(d)
    io.atomic_write_bytes(p, b"beta", preserve_mode=True)
    log["overwrite"] = p.read_bytes()
    io.atomic_write_bytes(str(p), b"\x00\xff", preserve_mode=True)
    log["binary"] = p.read_bytes()
    io.atomic_write_bytes(p, b"")
    log["empty"] = p.read_bytes()
    log["entries_after"] = _entries(d)
    if os.name != "nt":
        os.chmod(p, 0o640)
        io.atomic_write_bytes(p, b"mode")
        log["mode"] = stat.S_IMODE(p.stat().st_mode)

    q = d / "t.txt"
    io.atomic_write_text(q, "h\u00e9llo")
    log["text_bytes"] = q.read_bytes()
    io.atomic_write_text(q, "abc", encoding="utf-16")
    log["utf16_bytes"] = q.read_bytes()

    q.write_bytes(b"old")
    before = _entries(d)
    try:
        io.atomic_write_text(q, "caf\u00e9", encoding="ascii")
        log["encode_error"] = "none"
    except Exception as exc:  # noqa: BLE001
        log["encode_error"] = type(exc).__name__
    log["encode_after"] = q.read_bytes()
    log["encode_entries"] = _entries(d)
    assert log["encode_entries"] == before

    try:
        io.atomic_write_bytes(d / "missing" / "x.bin", b"x")
        log["missing_parent"] = "none"
    except Exception as exc:  # noqa: BLE001
        log["missing_parent"] = type(exc).__name__
    log["missing_parent_exists"] = (d / "missing").exists()

    adir = d / "adir"
    adir.mkdir()
    try:
        io.atomic_write_bytes(adir, b"x")
        log["dir_target"] = "none"
    except Exception as exc:  # noqa: BLE001
        log["dir_target"] = type(exc).__name__
    log["tmp_free"] = not [n for n in _entries(d) if n.endswith(".tmp")]
    return log


def test_io_atomic_write_equivalence(tmp_path, monkeypatch):
    from kimi_cli.utils import io

    ready = _native_fs_ready()
    logs = {}
    if ready:
        monkeypatch.delenv("KIMIX_NATIVE_FS", raising=False)
        assert io._fs_native_active(), "native FS gate must be active"
        logs["native"] = _run_io_scenario(tmp_path / "native")
        assert logs["native"]["write_ret"] is None
    monkeypatch.setenv("KIMIX_NATIVE_FS", "0")
    assert not io._fs_native_active()
    logs["fallback"] = _run_io_scenario(tmp_path / "fallback")
    fallback = logs["fallback"]
    assert fallback["write_ret"] is None
    assert fallback["create"] == b"alpha"
    assert fallback["overwrite"] == b"beta"
    assert fallback["binary"] == b"\x00\xff"
    assert fallback["empty"] == b""
    assert fallback["entries_after"] == ["f.bin"]
    assert fallback["text_bytes"] == "h\u00e9llo".encode("utf-8")
    assert fallback["utf16_bytes"] == "abc".encode("utf-16")
    assert fallback["encode_error"] == "UnicodeEncodeError"
    assert fallback["encode_after"] == b"old"
    assert fallback["missing_parent"] == "FileNotFoundError"
    assert fallback["missing_parent_exists"] is False
    assert fallback["dir_target"] in ("IsADirectoryError", "PermissionError")
    assert fallback["tmp_free"] is True
    if os.name != "nt":
        assert fallback["mode"] == 0o640
    if ready:
        assert logs["native"] == fallback


def _run_local_scenario(base: Path) -> dict:
    from kaos import local as local_mod

    d = base / "local"
    d.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    p = d / "f.txt"
    log["sync_ret"] = local_mod._atomic_write_bytes_sync(p, b"hello")
    log["bytes"] = p.read_bytes()
    log["entries"] = _entries(d)
    if os.name != "nt":
        os.chmod(p, 0o640)
        log["sync_ret2"] = local_mod._atomic_write_bytes_sync(p, b"world!")
        log["mode"] = stat.S_IMODE(p.stat().st_mode)

    kaos = local_mod.LocalKaos()
    log["writebytes_ret"] = asyncio.run(kaos.writebytes(str(d / "b.bin"), b"\x00\xff"))
    log["b_bytes"] = (d / "b.bin").read_bytes()
    log["writetext_ret"] = asyncio.run(
        kaos.writetext(str(d / "t.txt"), "h\u00e9llo", encoding="utf-8")
    )
    log["t_bytes"] = (d / "t.txt").read_bytes()
    (d / "e.txt").write_bytes(b"old")
    try:
        asyncio.run(kaos.writetext(str(d / "e.txt"), "caf\u00e9", encoding="ascii"))
        log["encode_error"] = "none"
    except Exception as exc:  # noqa: BLE001
        log["encode_error"] = type(exc).__name__
    log["e_bytes"] = (d / "e.txt").read_bytes()
    log["tmp_free"] = not [n for n in _entries(d) if n.endswith(".tmp")]
    return log


def test_kaos_local_write_equivalence(tmp_path, monkeypatch):
    from kaos import local as local_mod

    ready = _native_fs_ready()
    logs = {}
    if ready:
        monkeypatch.delenv("KIMIX_NATIVE_FS", raising=False)
        assert local_mod._native_fs_active() is not None
        logs["native"] = _run_local_scenario(tmp_path / "native")
    monkeypatch.setenv("KIMIX_NATIVE_FS", "0")
    assert local_mod._native_fs_active() is None
    logs["fallback"] = _run_local_scenario(tmp_path / "fallback")
    fallback = logs["fallback"]
    assert fallback["sync_ret"] == 5
    assert fallback["bytes"] == b"hello"
    assert fallback["writebytes_ret"] == 2
    assert fallback["b_bytes"] == b"\x00\xff"
    assert fallback["writetext_ret"] == 5
    assert fallback["t_bytes"] == "h\u00e9llo".encode("utf-8")
    assert fallback["encode_error"] == "UnicodeEncodeError"
    assert fallback["e_bytes"] == b"old"
    assert fallback["tmp_free"] is True
    if os.name != "nt":
        assert fallback["mode"] == 0o640
    if ready:
        assert logs["native"] == fallback


def test_shim_append_semantics(tmp_path, monkeypatch):
    fs = _fs_shim()
    ready = _native_fs_ready()
    modes = []
    if ready:
        monkeypatch.delenv("KIMIX_NATIVE_FS", raising=False)
        assert fs.native_active()
        modes.append("native")
    monkeypatch.setenv("KIMIX_NATIVE_FS", "0")
    assert not fs.native_active()
    modes.append("fallback")

    logs = {}
    for mode in modes:
        if mode == "native":
            monkeypatch.delenv("KIMIX_NATIVE_FS", raising=False)
        else:
            monkeypatch.setenv("KIMIX_NATIVE_FS", "0")
        d = tmp_path / mode
        d.mkdir()
        p = d / "a.txt"
        log = {
            "ret1": fs.atomic_append_bytes(p, b"abc"),
            "ret2": fs.atomic_append_text(p, "+\u00e9"),
            "bytes": p.read_bytes(),
            "entries": _entries(d),
        }
        if os.name != "nt":
            os.chmod(p, 0o640)
            log["ret3"] = fs.atomic_append_bytes(p, b"!")
            log["mode"] = stat.S_IMODE(p.stat().st_mode)
        # missing target is created
        q = d / "created.txt"
        log["ret_missing"] = fs.atomic_append_text(q, "new")
        log["missing_bytes"] = q.read_bytes()
        log["entries_all"] = _entries(d)
        logs[mode] = log
    base = logs[modes[-1]]
    assert base["ret1"] == 3
    assert base["ret2"] == 2
    assert base["bytes"] == b"abc+\xc3\xa9"
    assert base["ret_missing"] == 3
    assert base["missing_bytes"] == b"new"
    assert not [n for n in base["entries_all"] if n.endswith(".tmp")]
    if os.name != "nt":
        assert base["mode"] == 0o640
    if len(modes) == 2:
        assert logs["native"] == logs["fallback"]


def test_post_start_native_error_not_replayed(tmp_path, monkeypatch):
    """A native I/O error after the call starts propagates once (no replay)."""
    from kaos import local as local_mod
    from kimi_cli.utils import io

    class FakeNative:
        def __init__(self):
            self.calls = 0

        def native_active(self):
            return True

        def atomic_write_bytes(self, path, data, preserve_mode=True):
            self.calls += 1
            raise OSError(errno.EIO, "native boom")

        atomic_write_text = atomic_write_bytes

    # io.atomic_write_bytes
    fake = FakeNative()
    monkeypatch.setattr(io, "_NATIVE_FS", fake)
    monkeypatch.setattr(io, "_native_use_native", lambda kernel: True)
    target = tmp_path / "no_parent" / "x.bin"
    with pytest.raises(OSError) as ei:
        io.atomic_write_bytes(target, b"data")
    assert ei.value.errno == errno.EIO
    assert fake.calls == 1
    assert not target.exists()
    assert not (tmp_path / "no_parent").exists()

    # io.atomic_write_text
    fake2 = FakeNative()

    def fake_text(path, text, encoding="utf-8", errors="strict", preserve_mode=True):
        fake2.calls += 1
        raise OSError(errno.EIO, "native boom")

    fake2.atomic_write_text = fake_text  # type: ignore[method-assign]
    monkeypatch.setattr(io, "_NATIVE_FS", fake2)
    target2 = tmp_path / "no_parent2" / "x.txt"
    with pytest.raises(OSError) as ei2:
        io.atomic_write_text(target2, "text")
    assert ei2.value.errno == errno.EIO
    assert fake2.calls == 1
    assert not target2.exists()

    # kaos.local._atomic_write_bytes_sync
    fake3 = FakeNative()
    monkeypatch.setattr(local_mod, "_native_fs_active", lambda: fake3)
    target3 = tmp_path / "no_parent3" / "x.bin"
    with pytest.raises(OSError) as ei3:
        local_mod._atomic_write_bytes_sync(target3, b"data")
    assert ei3.value.errno == errno.EIO
    assert fake3.calls == 1
    assert not target3.exists()
    assert not (tmp_path / "no_parent3").exists()
