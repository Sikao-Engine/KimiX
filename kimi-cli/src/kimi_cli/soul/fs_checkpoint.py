"""Task-level filesystem checkpointing & atomic rollback.

A lightweight copy-on-write snapshotter stored under
``<session.dir>/checkpoints/``:

* ``create_checkpoint(checkpoint_id=None)`` records a manifest at a turn
  boundary (tiny JSON — zero file copies on read-only turns, zero git-index
  mutation).
* Before the first edit to any file after a checkpoint, the pre-edit bytes
  (or an ``{"existed": false}`` marker for newly created files) are recorded
  in every existing checkpoint manifest that does not already track that file.
  Bytes are content-addressed in a shared ``blobs/<xxh64>.bin`` directory.
* ``restore_checkpoint(checkpoint_id)`` restores every modified file via
  :func:`kimi_cli.utils.io.atomic_write_bytes_async` under ``keyed_locks`` and
  removes files created after the checkpoint, verifying hashes afterwards.

Manifests persist across restarts; :func:`validate_checkpoint_store` checks
every manifest + blob and returns the usable checkpoint ids so a resumed
session can validate its available checkpoints.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import orjson
import xxhash

from kimi_cli.tools.concurrency import file_lock_keys
from kimi_cli.utils.io import atomic_write_bytes, atomic_write_bytes_async
from kimi_cli.utils.keyed_lock import keyed_locks
from kimi_cli.utils.logging import logger

__all__ = [
    "CheckpointFile",
    "CheckpointInfo",
    "CheckpointNotFoundError",
    "FS_CHECKPOINTS_DIR_NAME",
    "FsCheckpointStore",
    "RollbackReport",
    "get_fs_checkpoint_store",
    "record_pre_edit_for_session",
    "validate_checkpoint_store",
]

FS_CHECKPOINTS_DIR_NAME = "checkpoints"
MANIFEST_NAME = "manifest.json"
BLOBS_DIR_NAME = "blobs"
STATE_NAME = "state.json"
_CHECKPOINT_VERSION = 1


class CheckpointNotFoundError(KeyError):
    """Raised when a requested filesystem checkpoint id does not exist."""


@dataclass(slots=True)
class CheckpointFile:
    """One recorded pre-edit file state inside a checkpoint manifest."""

    existed: bool
    hash: str = ""
    size: int = 0
    blob: str = ""
    mode: int | None = None
    recorded_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "existed": bool(self.existed),
            "recorded_at": float(self.recorded_at),
        }
        if self.existed:
            payload.update(
                {
                    "hash": self.hash,
                    "size": int(self.size),
                    "blob": self.blob,
                    "mode": self.mode,
                }
            )
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CheckpointFile":
        existed = bool(data.get("existed"))
        mode = data.get("mode")
        if isinstance(mode, bool) or not isinstance(mode, int):
            mode = None
        try:
            size = int(data.get("size") or 0)
        except (TypeError, ValueError):
            size = 0
        try:
            recorded_at = float(data.get("recorded_at") or 0.0)
        except (TypeError, ValueError):
            recorded_at = 0.0
        return cls(
            existed=existed,
            hash=str(data.get("hash") or ""),
            size=size,
            blob=str(data.get("blob") or ""),
            mode=mode,
            recorded_at=recorded_at,
        )


@dataclass(slots=True)
class CheckpointInfo:
    """Summary of one checkpoint manifest."""

    checkpoint_id: str
    seq: int
    created_at: float
    label: str = ""
    path: Path | None = None
    files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "seq": self.seq,
            "created_at": self.created_at,
            "label": self.label,
            "files": list(self.files),
            "metadata": dict(self.metadata),
        }


@dataclass(slots=True)
class RollbackReport:
    """Outcome of :meth:`FsCheckpointStore.restore_checkpoint`."""

    checkpoint_id: str = ""
    restored: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    verified: int = 0
    failed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.failed and not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "ok": self.ok,
            "restored": list(self.restored),
            "removed": list(self.removed),
            "verified": self.verified,
            "failed": list(self.failed),
            "errors": list(self.errors),
            "duration_s": self.duration_s,
        }

    def render(self) -> str:
        parts = [f"Rollback to checkpoint `{self.checkpoint_id}`:"]
        parts.append(f"- restored {len(self.restored)} file(s)")
        if self.restored:
            parts.append("  " + ", ".join(self.restored[:10]))
        parts.append(f"- removed {len(self.removed)} file(s) created after checkpoint")
        if self.removed:
            parts.append("  " + ", ".join(self.removed[:10]))
        parts.append(f"- verified {self.verified} hash(es)")
        if self.failed:
            parts.append(f"- FAILED: {', '.join(self.failed[:10])}")
        if self.errors:
            parts.append("- errors:")
            parts.extend(f"  - {err}" for err in self.errors[:5])
        return "\n".join(parts)


def _file_hash(data: bytes) -> str:
    return xxhash.xxh64(data).hexdigest()


def _sanitize_checkpoint_id(raw: str) -> str:
    text = str(raw or "").strip()
    cleaned = "".join(ch for ch in text if ch.isalnum() or ch in ("_", "-"))
    return cleaned[:64]


class FsCheckpointStore:
    """Copy-on-write filesystem checkpoint store for one session directory."""

    def __init__(
        self,
        session_dir: str | Path,
        *,
        work_dir: str | Path | None = None,
    ) -> None:
        self._session_dir = Path(str(session_dir))
        self._root = self._session_dir / FS_CHECKPOINTS_DIR_NAME
        self._blobs = self._root / BLOBS_DIR_NAME
        self._state_path = self._root / STATE_NAME
        self._lock = threading.RLock()
        self._work_dir: Path | None = (
            Path(str(work_dir))
            if work_dir is not None and str(work_dir).strip()
            else None
        )
        self._next_seq: int = 1
        self._active_id: str | None = None
        self._context_map: dict[str, str] = {}
        self._load_state()

    # ── accessors ────────────────────────────────────────────────────────

    @property
    def root(self) -> Path:
        return self._root

    @property
    def session_dir(self) -> Path:
        return self._session_dir

    @property
    def work_dir(self) -> Path | None:
        return self._work_dir

    @property
    def active_checkpoint_id(self) -> str | None:
        with self._lock:
            if self._active_id and self._manifest_path(self._active_id).is_file():
                return self._active_id
            return self._latest_from_disk()

    # ── state / manifest persistence ─────────────────────────────────────

    def _load_state(self) -> None:
        try:
            self._root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        try:
            if self._state_path.is_file():
                data = orjson.loads(self._state_path.read_bytes())
                if isinstance(data, Mapping):
                    raw_seq = data.get("next_seq")
                    if isinstance(raw_seq, int) and not isinstance(raw_seq, bool):
                        self._next_seq = max(1, raw_seq)
                    active = data.get("active_id")
                    self._active_id = str(active) if isinstance(active, str) and active else None
                    ctx_map = data.get("context_map")
                    if isinstance(ctx_map, Mapping):
                        self._context_map = {
                            str(k): str(v)
                            for k, v in ctx_map.items()
                            if isinstance(k, (str, int)) and isinstance(v, str)
                        }
        except Exception:  # noqa: BLE001 — corrupt state degrades gracefully
            pass
        # Reconcile next_seq with checkpoint directories on disk.
        try:
            for info in self.list_checkpoints():
                self._next_seq = max(self._next_seq, info.seq + 1)
        except Exception:
            pass

    def _save_state(self) -> None:
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            payload = orjson.dumps(
                {
                    "version": _CHECKPOINT_VERSION,
                    "next_seq": int(self._next_seq),
                    "active_id": self._active_id,
                    "context_map": dict(self._context_map),
                },
                option=orjson.OPT_INDENT_2,
            )
            atomic_write_bytes(self._state_path, payload)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to persist checkpoint state: {err}", err=exc)

    def _checkpoint_dir(self, checkpoint_id: str) -> Path:
        return self._root / checkpoint_id

    def _manifest_path(self, checkpoint_id: str) -> Path:
        return self._checkpoint_dir(checkpoint_id) / MANIFEST_NAME

    def _read_manifest(self, checkpoint_id: str) -> dict[str, Any] | None:
        try:
            path = self._manifest_path(checkpoint_id)
            if not path.is_file():
                return None
            data = orjson.loads(path.read_bytes())
            return dict(data) if isinstance(data, Mapping) else None
        except Exception:  # noqa: BLE001
            return None

    def _write_manifest(self, checkpoint_id: str, manifest: Mapping[str, Any]) -> None:
        directory = self._checkpoint_dir(checkpoint_id)
        directory.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(
            self._manifest_path(checkpoint_id),
            orjson.dumps(dict(manifest), option=orjson.OPT_INDENT_2),
        )

    # ── path helpers ─────────────────────────────────────────────────────

    def _canonical_path(self, path: str | Path) -> Path:
        candidate = Path(str(path))
        if not candidate.is_absolute() and self._work_dir is not None:
            candidate = self._work_dir / candidate
        try:
            return candidate.resolve(strict=False)
        except OSError:
            return candidate

    def key_for_path(self, path: str | Path) -> str:
        """Manifest key: work-dir-relative POSIX path when inside the work dir."""
        canonical = self._canonical_path(path)
        if self._work_dir is not None:
            try:
                rel = canonical.relative_to(self._work_dir.resolve())
                return rel.as_posix()
            except Exception:
                pass
        return canonical.as_posix()

    def path_for_key(self, key: str) -> Path:
        candidate = Path(str(key))
        if candidate.is_absolute() or self._work_dir is None:
            return candidate
        return self._work_dir / key

    # ── listing / creation ───────────────────────────────────────────────

    def list_checkpoints(self) -> list[CheckpointInfo]:
        """Return all valid checkpoint manifests ordered by creation sequence."""
        out: list[CheckpointInfo] = []
        try:
            if not self._root.is_dir():
                return out
            for entry in self._root.iterdir():
                if not entry.is_dir() or entry.name == BLOBS_DIR_NAME:
                    continue
                manifest = self._read_manifest(entry.name)
                if manifest is None:
                    continue
                raw_seq = manifest.get("seq")
                try:
                    seq = int(raw_seq) if raw_seq is not None else 0
                except (TypeError, ValueError):
                    seq = 0
                try:
                    created_at = float(manifest.get("created_at") or 0.0)
                except (TypeError, ValueError):
                    created_at = 0.0
                files = manifest.get("files")
                metadata = manifest.get("metadata")
                out.append(
                    CheckpointInfo(
                        checkpoint_id=str(manifest.get("checkpoint_id") or entry.name),
                        seq=seq,
                        created_at=created_at,
                        label=str(manifest.get("label") or ""),
                        path=entry,
                        files=list(files.keys()) if isinstance(files, Mapping) else [],
                        metadata=dict(metadata) if isinstance(metadata, Mapping) else {},
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to list checkpoints: {err}", err=exc)
        out.sort(key=lambda info: (info.seq, info.created_at, info.checkpoint_id))
        return out

    def _latest_from_disk(self) -> str | None:
        items = self.list_checkpoints()
        if not items:
            return None
        return items[-1].checkpoint_id

    def create_checkpoint(
        self,
        checkpoint_id: str | int | None = None,
        *,
        label: str = "",
        metadata: Mapping[str, Any] | None = None,
        context_checkpoint_id: int | None = None,
    ) -> str:
        """Create (or return an existing) checkpoint manifest.

        ``checkpoint_id`` may be omitted (allocates ``cp_0001``…), an integer
        (mapped to ``cp_<n:04d>`` — matching context checkpoint ids used by
        D-Mail) or an explicit string id.
        """
        with self._lock:
            try:
                self._root.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            seq: int
            if checkpoint_id is None:
                seq = self._next_seq
                cid = f"cp_{seq:04d}"
                self._next_seq = max(self._next_seq, seq + 1)
            elif isinstance(checkpoint_id, int) and not isinstance(checkpoint_id, bool):
                seq = max(0, int(checkpoint_id))
                cid = f"cp_{seq:04d}"
                self._next_seq = max(self._next_seq, seq + 1)
            else:
                cleaned = _sanitize_checkpoint_id(str(checkpoint_id))
                if not cleaned:
                    seq = self._next_seq
                    cid = f"cp_{seq:04d}"
                else:
                    cid = cleaned
                    if cid.startswith("cp_") and cid[3:].isdigit():
                        seq = int(cid[3:])
                        self._next_seq = max(self._next_seq, seq + 1)
                    else:
                        seq = self._next_seq
                        self._next_seq += 1
            existing = self._read_manifest(cid)
            if existing is None:
                manifest: dict[str, Any] = {
                    "version": _CHECKPOINT_VERSION,
                    "checkpoint_id": cid,
                    "seq": seq,
                    "created_at": time.time(),
                    "label": str(label or ""),
                    "work_dir": str(self._work_dir) if self._work_dir else "",
                    "metadata": dict(metadata or {}),
                    "files": {},
                }
                try:
                    self._write_manifest(cid, manifest)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Failed to write checkpoint manifest: {err}", err=exc)
            self._active_id = cid
            if context_checkpoint_id is not None:
                self._context_map[str(int(context_checkpoint_id))] = cid
            self._save_state()
            return cid

    def link_context_checkpoint(self, context_checkpoint_id: int, fs_checkpoint_id: str) -> None:
        """Remember the mapping between a context checkpoint and fs checkpoint."""
        with self._lock:
            self._context_map[str(int(context_checkpoint_id))] = str(fs_checkpoint_id)
            self._save_state()

    # ── copy-on-write recording ──────────────────────────────────────────

    def _store_blob_locked(self, data: bytes) -> tuple[str, str]:
        digest = _file_hash(data)
        blob_name = f"{digest}.bin"
        blob_path = self._blobs / blob_name
        if not blob_path.is_file():
            try:
                self._blobs.mkdir(parents=True, exist_ok=True)
                atomic_write_bytes(blob_path, data)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Failed to store checkpoint blob: {err}", err=exc)
        return digest, blob_name

    def _path_is_internal(self, canonical: Path) -> bool:
        try:
            canonical.relative_to(self._root.resolve(strict=False))
            return True
        except Exception:
            pass
        try:
            canonical.relative_to(self._session_dir.resolve(strict=False))
            return True
        except Exception:
            return False

    def record_pre_edit(
        self,
        path: str | Path,
        *,
        checkpoint_id: str | None = None,
    ) -> list[str]:
        """Record the pre-edit bytes of *path* in every unrecorded checkpoint.

        Called right before the first write to a file.  Idempotent per
        checkpoint: a file already present in a manifest is never overwritten.
        Returns the checkpoint ids that recorded the file.
        """
        recorded: list[str] = []
        try:
            canonical = self._canonical_path(path)
            if self._path_is_internal(canonical):
                return recorded
            key = self.key_for_path(canonical)
            with self._lock:
                if checkpoint_id is not None:
                    targets = [self._resolve_checkpoint_id(checkpoint_id)]
                else:
                    targets = [info.checkpoint_id for info in self.list_checkpoints()]
                if not targets:
                    return recorded
                existed = False
                data = b""
                mode: int | None = None
                try:
                    if canonical.is_file():
                        st = canonical.stat()
                        data = canonical.read_bytes()
                        existed = True
                        with contextlib.suppress(OSError):
                            mode = st.st_mode & 0o7777
                except OSError:
                    existed = False
                now = time.time()
                digest = ""
                blob_name = ""
                if existed:
                    digest, blob_name = self._store_blob_locked(data)
                for cid in targets:
                    manifest = self._read_manifest(cid)
                    if manifest is None:
                        continue
                    files = manifest.get("files")
                    if not isinstance(files, dict):
                        files = {}
                        manifest["files"] = files
                    if key in files:
                        continue
                    entry = CheckpointFile(
                        existed=existed,
                        hash=digest,
                        size=len(data),
                        blob=blob_name,
                        mode=mode,
                        recorded_at=now,
                    )
                    files[key] = entry.to_dict()
                    manifest["updated_at"] = now
                    try:
                        self._write_manifest(cid, manifest)
                        recorded.append(cid)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            "Failed to record checkpoint file {key} in {cid}: {err}",
                            key=key,
                            cid=cid,
                            err=exc,
                        )
        except Exception as exc:  # noqa: BLE001 — recording must never break a write
            logger.debug("Checkpoint pre-edit recording failed: {err}", err=exc)
        return recorded

    # ── id resolution / restore ──────────────────────────────────────────

    def _resolve_checkpoint_id(self, checkpoint_id: str | int | None) -> str:
        if checkpoint_id is None or checkpoint_id == "latest":
            cid = self._active_id or self._latest_from_disk()
            if cid and self._manifest_path(cid).is_file():
                return cid
            raise CheckpointNotFoundError("No filesystem checkpoint exists yet.")
        if isinstance(checkpoint_id, int) and not isinstance(checkpoint_id, bool):
            mapped = self._context_map.get(str(int(checkpoint_id)))
            if mapped and self._manifest_path(mapped).is_file():
                return mapped
            candidate = f"cp_{max(0, int(checkpoint_id)):04d}"
            if self._manifest_path(candidate).is_file():
                return candidate
            raw = str(int(checkpoint_id))
            if self._manifest_path(raw).is_file():
                return raw
            raise CheckpointNotFoundError(
                f"No filesystem checkpoint for id {checkpoint_id}."
            )
        text = str(checkpoint_id).strip()
        if text.isdigit():
            return self._resolve_checkpoint_id(int(text))
        cleaned = _sanitize_checkpoint_id(text)
        if cleaned and self._manifest_path(cleaned).is_file():
            return cleaned
        raise CheckpointNotFoundError(f"Checkpoint `{checkpoint_id}` not found.")

    async def restore_checkpoint(
        self,
        checkpoint_id: str | int | None = None,
        *,
        verify: bool = True,
    ) -> RollbackReport:
        """Restore every file recorded in *checkpoint_id*'s manifest.

        Restores existing files byte-for-byte via ``atomic_write_bytes_async``
        under ``keyed_locks`` and removes files that did not exist at the
        checkpoint.  Hash verification runs after each restore.
        """
        started = time.monotonic()
        with self._lock:
            cid = self._resolve_checkpoint_id(checkpoint_id)
            manifest = self._read_manifest(cid)
        if manifest is None:
            raise CheckpointNotFoundError(f"Checkpoint `{cid}` manifest is unreadable.")
        files = manifest.get("files")
        entries: dict[str, Any] = dict(files) if isinstance(files, Mapping) else {}
        report = RollbackReport(checkpoint_id=cid)
        for key, raw_entry in entries.items():
            if not isinstance(key, str) or not isinstance(raw_entry, Mapping):
                continue
            entry = CheckpointFile.from_dict(raw_entry)
            target = self.path_for_key(key)
            if not entry.existed:
                try:
                    if target.exists():
                        target.unlink()
                        report.removed.append(key)
                    else:
                        report.removed.append(key)
                except Exception as exc:  # noqa: BLE001
                    report.failed.append(key)
                    report.errors.append(f"remove {key}: {exc}")
                continue
            blob_path = self._blobs / (entry.blob or f"{entry.hash}.bin")
            try:
                if not blob_path.is_file():
                    report.failed.append(key)
                    report.errors.append(f"missing backup blob for {key}")
                    continue
                data = blob_path.read_bytes()
                if entry.hash and _file_hash(data) != entry.hash:
                    report.failed.append(key)
                    report.errors.append(f"backup blob hash mismatch for {key}")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                async with keyed_locks(file_lock_keys(str(target))):
                    await atomic_write_bytes_async(
                        target, data, preserve_mode=entry.mode is not None
                    )
                if verify and entry.hash:
                    try:
                        actual = _file_hash(target.read_bytes())
                    except OSError as exc:
                        report.failed.append(key)
                        report.errors.append(f"verify read failed for {key}: {exc}")
                        continue
                    if actual != entry.hash:
                        report.failed.append(key)
                        report.errors.append(f"post-restore hash mismatch for {key}")
                        continue
                report.restored.append(key)
                report.verified += 1
            except Exception as exc:  # noqa: BLE001
                report.failed.append(key)
                report.errors.append(f"restore {key}: {exc}")
        report.duration_s = time.monotonic() - started
        return report

    # ── validation across restarts ───────────────────────────────────────

    def validate_checkpoints(self) -> list[str]:
        """Return checkpoint ids whose manifests + backup blobs are usable."""
        valid: list[str] = []
        for info in self.list_checkpoints():
            manifest = self._read_manifest(info.checkpoint_id)
            if manifest is None:
                continue
            files = manifest.get("files")
            entries = files if isinstance(files, Mapping) else {}
            ok = True
            for raw_entry in entries.values():
                if not isinstance(raw_entry, Mapping):
                    ok = False
                    break
                entry = CheckpointFile.from_dict(raw_entry)
                if not entry.existed:
                    continue
                blob_path = self._blobs / (entry.blob or f"{entry.hash}.bin")
                try:
                    if not blob_path.is_file():
                        ok = False
                        break
                    data = blob_path.read_bytes()
                    if entry.hash and _file_hash(data) != entry.hash:
                        ok = False
                        break
                except OSError:
                    ok = False
                    break
            if ok:
                valid.append(info.checkpoint_id)
        return valid


# ---------------------------------------------------------------------------
# Session integration helpers (failure-isolated)
# ---------------------------------------------------------------------------

_STORE_KEY = "_fs_checkpoint_store"


def get_fs_checkpoint_store(session: Any) -> FsCheckpointStore | None:
    """Lazily construct/attach the session's :class:`FsCheckpointStore`."""
    try:
        if session is None:
            return None
        data = getattr(session, "custom_data", None)
        if isinstance(data, dict):
            existing = data.get(_STORE_KEY)
            if isinstance(existing, FsCheckpointStore):
                return existing
        session_dir = getattr(session, "dir", None)
        if session_dir is None:
            return None
        work_dir = getattr(session, "work_dir", None)
        store = FsCheckpointStore(
            session_dir,
            work_dir=str(work_dir) if work_dir is not None else None,
        )
        if isinstance(data, dict):
            data[_STORE_KEY] = store
        return store
    except Exception:  # noqa: BLE001
        return None


def record_pre_edit_for_session(session: Any, path: str | Path) -> None:
    """Hook called by write/edit/apply_patch before publishing a file.

    Failure-isolated: when the session has no checkpoint store or no
    checkpoints exist yet this is a fast no-op.
    """
    try:
        store = get_fs_checkpoint_store(session)
        if store is not None:
            store.record_pre_edit(path)
    except Exception:  # noqa: BLE001 — must never break a write
        pass


def validate_checkpoint_store(session_dir: str | Path) -> list[str]:
    """Validate persisted checkpoint manifests for a resumed session."""
    try:
        store = FsCheckpointStore(session_dir)
        return store.validate_checkpoints()
    except Exception:  # noqa: BLE001
        return []
