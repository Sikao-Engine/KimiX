"""Disk cache for auto-mode middle choices (cursor, pins, cooldowns, memos)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import orjson

logger = logging.getLogger("kimix.middle.state")

try:  # light import: stdlib + orjson + native_loader
    from kimi_cli.utils.io import atomic_write_bytes
except Exception:  # pragma: no cover - defensive fallback for partial envs
    def atomic_write_bytes(path: Path, data: bytes, *, preserve_mode: bool = True) -> None:
        path = Path(path)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)


class StateStore:
    def __init__(
        self,
        path: Path | str,
        config_hash: str,
        *,
        enabled: bool,
        flush_ms: int,
        schema: int = 1,
    ) -> None:
        self.path = Path(path)
        self.config_hash = config_hash
        self.enabled = bool(enabled)
        self.flush_ms = int(flush_ms)
        self.schema = schema
        self.last_saved_at: float | None = None
        self.disk_saved_at: float | None = None
        self._flush_task: asyncio.Task | None = None
        self._dirty = False
        self._degraded = False
        self._config_mismatch_warned = False
        self._write_failure_logged = False
        self._cas_warned = False

    # ── load ─────────────────────────────────────────────────────────────

    def _backup_corrupt(self) -> Path | None:
        base = self.path.with_name(self.path.name + f".bak-{int(time.time())}")
        candidate = base
        counter = 1
        while candidate.exists():
            candidate = base.with_name(base.name + f"-{counter}")
            counter += 1
        try:
            os.replace(self.path, candidate)
            return candidate
        except OSError as exc:
            logger.warning("middle state file %s is corrupt and could not be renamed: %s", self.path, exc)
            return None

    def load(self) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        if not self.path.exists():
            return None
        try:
            raw = self.path.read_bytes()
            data = orjson.loads(raw)
        except (OSError, orjson.JSONDecodeError, ValueError):
            bak = self._backup_corrupt()
            if bak is not None:
                logger.warning(
                    "middle state file %s is corrupt; renamed to %s and starting empty",
                    self.path,
                    bak,
                )
            self.disk_saved_at = None
            return None
        if not isinstance(data, dict):
            bak = self._backup_corrupt()
            if bak is not None:
                logger.warning(
                    "middle state file %s is not a JSON object; renamed to %s and starting empty",
                    self.path,
                    bak,
                )
            self.disk_saved_at = None
            return None
        if data.get("schema") != self.schema:
            return None
        saved = data.get("saved_at")
        if isinstance(saved, (int, float)) and not isinstance(saved, bool):
            self.disk_saved_at = float(saved)
        return data

    # ── debounced single-flight writes ───────────────────────────────────

    def request_flush(self, snapshot_getter: Callable[[], dict]) -> None:
        if not self.enabled or self._degraded:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._flush_task is not None and not self._flush_task.done():
            self._dirty = True
            return
        self._dirty = False
        task = asyncio.create_task(self._flush_loop(snapshot_getter))
        self._flush_task = task

        def _done_callback(t: asyncio.Task) -> None:
            if self._flush_task is t:
                self._flush_task = None

        task.add_done_callback(_done_callback)

    async def _flush_loop(self, snapshot_getter: Callable[[], dict]) -> None:
        try:
            while True:
                await asyncio.sleep(max(0, self.flush_ms) / 1000.0)
                self._dirty = False
                try:
                    snap = snapshot_getter()
                except Exception:
                    logger.debug("middle state snapshot failed", exc_info=True)
                    return
                await asyncio.to_thread(self._write_snapshot, snap)
                if not self._dirty or self._degraded:
                    return
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("middle state flush loop failed", exc_info=True)

    def _write_snapshot(self, snap: dict[str, Any]) -> None:
        if not self.enabled or self._degraded:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists():
                try:
                    existing = orjson.loads(self.path.read_bytes())
                except Exception:
                    existing = None
                if isinstance(existing, dict):
                    existing_hash = existing.get("config_hash")
                    if existing_hash is not None and existing_hash != self.config_hash:
                        if not self._config_mismatch_warned:
                            self._config_mismatch_warned = True
                            logger.warning(
                                "middle state file %s has a different config_hash; not overwriting",
                                self.path,
                            )
                        return
                    existing_saved = existing.get("saved_at") or 0
                    snap_saved = snap.get("saved_at") or 0
                    if (
                        isinstance(existing_saved, (int, float))
                        and not isinstance(existing_saved, bool)
                        and isinstance(snap_saved, (int, float))
                        and not isinstance(snap_saved, bool)
                        and existing_saved > snap_saved
                    ):
                        return
            data = orjson.dumps(snap, option=orjson.OPT_INDENT_2)
            atomic_write_bytes(self.path, data)
            saved = snap.get("saved_at")
            if isinstance(saved, (int, float)) and not isinstance(saved, bool):
                self.last_saved_at = float(saved)
                self.disk_saved_at = float(saved)
        except Exception as exc:
            if not self._write_failure_logged:
                self._write_failure_logged = True
                logger.debug(
                    "middle state write failed (%s); continuing in memory-only mode",
                    exc,
                )
            self._degraded = True

    async def flush_now(self, snapshot_getter: Callable[[], dict]) -> None:
        if not self.enabled or self._degraded:
            return
        task = self._flush_task
        if task is not None and not task.done():
            self._dirty = False
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
        self._flush_task = None
        if self._degraded:
            return
        try:
            snap = snapshot_getter()
        except Exception:
            return
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._write_snapshot, snap)

    # ── disk helpers ─────────────────────────────────────────────────────

    async def cancel_pending(self) -> None:
        task = self._flush_task
        self._flush_task = None
        self._dirty = False
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task

    def delete_file(self) -> bool:
        try:
            if self.path.exists():
                self.path.unlink()
                self.disk_saved_at = None
                return True
        except OSError as exc:
            logger.debug("failed to delete middle state file %s: %s", self.path, exc)
        return False

    def read_disk_saved_at(self) -> float | None:
        try:
            data = orjson.loads(self.path.read_bytes())
        except Exception:
            self.disk_saved_at = None
            return None
        if isinstance(data, dict):
            saved = data.get("saved_at")
            if isinstance(saved, (int, float)) and not isinstance(saved, bool):
                self.disk_saved_at = float(saved)
                return float(saved)
        return None
