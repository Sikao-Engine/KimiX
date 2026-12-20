from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import orjson
import pytest

from kimix.middle import state as state_module
from kimix.middle.config import load_middle_config
from kimix.middle.ring import ProviderRing
from kimix.middle.state import StateStore
from middle_helpers import default_settings, make_middle_config, make_provider


def _snapshot(saved_at: float = 100.0, config_hash: str = "hash-1") -> dict:
    return {
        "schema": 1,
        "config_hash": config_hash,
        "saved_at": saved_at,
        "cursor": {"index": 0, "alias": "a"},
        "pin_table": {},
        "cooldown": {},
        "param_memo": {},
        "reasoning_echo": {},
    }


async def test_round_trip_write_and_load(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    snap = _snapshot(saved_at=123.5)
    await store.flush_now(lambda: snap)
    assert path.exists()
    assert orjson.loads(path.read_bytes()) == snap
    assert store.last_saved_at == 123.5

    store2 = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    loaded = store2.load()
    assert loaded == snap
    assert store2.disk_saved_at == 123.5
    assert store2.read_disk_saved_at() == 123.5


async def test_debounce_coalesces_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.json"
    calls: list[dict] = []
    real_write = state_module.atomic_write_bytes

    def spy(target: Path, data: bytes, **kwargs):
        calls.append(orjson.loads(data))
        return real_write(target, data, **kwargs)

    monkeypatch.setattr(state_module, "atomic_write_bytes", spy)
    store = StateStore(path, "hash-1", enabled=True, flush_ms=30)
    counter = {"n": 0}

    def getter() -> dict:
        counter["n"] += 1
        return _snapshot(saved_at=float(counter["n"]))

    for _ in range(10):
        store.request_flush(getter)
    await asyncio.sleep(0.2)
    assert len(calls) == 1
    assert counter["n"] == 1


async def test_flush_now_cancels_pending_sleep_and_writes_latest(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10_000)
    store.request_flush(lambda: _snapshot(saved_at=1.0))
    await store.flush_now(lambda: _snapshot(saved_at=2.0))
    assert path.exists()
    assert orjson.loads(path.read_bytes())["saved_at"] == 2.0


def test_schema_mismatch_returns_none_without_rename(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_bytes(orjson.dumps({"schema": 99, "saved_at": 5}))
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    assert store.load() is None
    assert path.exists()


def test_corrupt_json_renamed_to_bak(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = tmp_path / "state.json"
    path.write_text("{broken json", encoding="utf-8")
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    with caplog.at_level(logging.WARNING, logger="kimix.middle.state"):
        assert store.load() is None
    assert not path.exists()
    backups = list(tmp_path.glob("state.json.bak-*"))
    assert len(backups) == 1
    assert "corrupt" in caplog.text


def test_corrupt_non_object_renamed(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_bytes(b"[1, 2, 3]")
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    assert store.load() is None
    assert not path.exists()
    assert list(tmp_path.glob("state.json.bak-*"))


def test_missing_file_returns_none(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "missing.json", "hash", enabled=True, flush_ms=10)
    assert store.load() is None


def test_corrupt_rename_failure_tolerated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "state.json"
    path.write_text("not json", encoding="utf-8")

    def fail_replace(src, dst):
        raise OSError("locked")

    monkeypatch.setattr(state_module.os, "replace", fail_replace)
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    with caplog.at_level(logging.WARNING, logger="kimix.middle.state"):
        assert store.load() is None
    assert path.exists()
    assert "could not be renamed" in caplog.text


async def test_persist_state_false_is_memory_only(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_bytes(orjson.dumps(_snapshot()))
    store = StateStore(path, "hash-1", enabled=False, flush_ms=10)
    assert store.load() is None
    store.request_flush(lambda: _snapshot(saved_at=50))
    await store.flush_now(lambda: _snapshot(saved_at=50))
    assert orjson.loads(path.read_bytes())["saved_at"] == 100.0  # untouched
    assert store.delete_file() is True
    assert not path.exists()


async def test_write_failure_degrades_to_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "state.json"
    calls = {"n": 0}

    def fail_write(target: Path, data: bytes, **kwargs):
        calls["n"] += 1
        raise OSError("read-only")

    monkeypatch.setattr(state_module, "atomic_write_bytes", fail_write)
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    with caplog.at_level(logging.DEBUG, logger="kimix.middle.state"):
        await store.flush_now(lambda: _snapshot(saved_at=1.0))
        assert store._degraded is True
        await store.flush_now(lambda: _snapshot(saved_at=2.0))
    assert calls["n"] == 1
    assert "memory-only" in caplog.text


async def test_unwritable_parent_path_degrades(tmp_path: Path) -> None:
    file_parent = tmp_path / "not_a_dir"
    file_parent.write_text("x", encoding="utf-8")
    store = StateStore(file_parent / "state.json", "hash-1", enabled=True, flush_ms=10)
    await store.flush_now(lambda: _snapshot(saved_at=1.0))
    assert store._degraded is True
    assert store.last_saved_at is None


async def test_cas_config_hash_mismatch_skips_write(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "state.json"
    existing = _snapshot(saved_at=100.0, config_hash="other-hash")
    path.write_bytes(orjson.dumps(existing))
    store = StateStore(path, "our-hash", enabled=True, flush_ms=10)
    with caplog.at_level(logging.WARNING, logger="kimix.middle.state"):
        await store.flush_now(lambda: _snapshot(saved_at=200.0, config_hash="our-hash"))
    assert orjson.loads(path.read_bytes()) == existing
    assert "different config_hash" in caplog.text


async def test_cas_older_snapshot_does_not_overwrite_newer(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    existing = _snapshot(saved_at=500.0, config_hash="hash-1")
    path.write_bytes(orjson.dumps(existing))
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    await store.flush_now(lambda: _snapshot(saved_at=100.0, config_hash="hash-1"))
    assert orjson.loads(path.read_bytes())["saved_at"] == 500.0


async def test_cas_last_writer_wins_for_newer_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_bytes(orjson.dumps(_snapshot(saved_at=100.0, config_hash="hash-1")))
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    await store.flush_now(lambda: _snapshot(saved_at=200.0, config_hash="hash-1"))
    assert orjson.loads(path.read_bytes())["saved_at"] == 200.0


def test_delete_file_and_read_disk_saved_at(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    store = StateStore(path, "hash-1", enabled=True, flush_ms=10)
    assert store.delete_file() is False
    path.write_bytes(orjson.dumps(_snapshot(saved_at=42.0)))
    assert store.read_disk_saved_at() == 42.0
    assert store.delete_file() is True
    assert not path.exists()
    assert store.read_disk_saved_at() is None


async def test_state_content_has_no_raw_key_or_prompt(tmp_path: Path) -> None:
    secret_key = "sk-super-secret-key-0123456789"
    _, cfg = make_middle_config(
        tmp_path,
        {"a": make_provider("a", api_key=secret_key)},
        **default_settings(tmp_path),
    )
    ring = ProviderRing(cfg)
    ring.param_memo["a"] = {"logit_bias"}
    ring.reasoning_echo["a"] = "always"
    snap = ring.snapshot(cfg.config_hash)
    path = tmp_path / "state.json"
    store = StateStore(path, cfg.config_hash, enabled=True, flush_ms=10)
    await store.flush_now(lambda: snap)
    text = path.read_text(encoding="utf-8")
    assert secret_key not in text
    assert "messages" not in text
    assert "secret prompt" not in text
    assert "logit_bias" in text
    assert "always" in text
