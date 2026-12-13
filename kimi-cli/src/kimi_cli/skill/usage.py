"""Skill usage store with 30-day half-life exponential decay (MiniMax Code §3.4).

Tracks skill load frequency across sessions so budgeted skill catalogs rank
frequently and recently used skills ahead of rarely used ones.

Design guarantees:
- 30-day half-life exponential decay:
  ``effective_score(t) = stored_score * 0.5 ** ((t - last_used_at) / HALF_LIFE_SECONDS)``
- Atomic JSON persistence via ``orjson`` + temp file + ``os.replace``.
- Failure-isolated: disk or parse errors degrade gracefully to empty/in-memory
  state and never interrupt tool execution or startup.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import orjson

from kimi_cli.share import get_share_dir
from kimi_cli.utils.logging import logger

HALF_LIFE_DAYS = 30.0
HALF_LIFE_SECONDS = HALF_LIFE_DAYS * 86_400.0


def decay_factor(elapsed_seconds: float, *, half_life_seconds: float = HALF_LIFE_SECONDS) -> float:
    """Compute exponential decay weight in ``(0, 1]`` for *elapsed_seconds*."""
    if elapsed_seconds <= 0.0 or half_life_seconds <= 0.0:
        return 1.0
    return 0.5 ** (elapsed_seconds / half_life_seconds)


def default_skill_usage_path() -> Path:
    return get_share_dir() / "skill_usage.json"


@dataclass(slots=True)
class SkillUsageRecord:
    score: float
    last_used_at: float
    total_uses: int = 1


class SkillUsageStore:
    """Thread-safe, atomically persisted skill usage tracker."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        half_life_seconds: float = HALF_LIFE_SECONDS,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self._half_life_seconds = half_life_seconds
        self._lock = threading.RLock()
        self._records: dict[str, SkillUsageRecord] = {}
        if self._path is not None and self._path.exists():
            self._load_locked()

    @classmethod
    def default(cls) -> SkillUsageStore:
        try:
            return cls(default_skill_usage_path())
        except Exception as exc:  # noqa: BLE001
            logger.warning("Cannot open default skill usage store: {err}", err=exc)
            return cls(None)

    @property
    def path(self) -> Path | None:
        return self._path

    @staticmethod
    def _norm(name: str) -> str:
        return name.strip().lower()

    def _load_locked(self) -> None:
        if self._path is None or not self._path.exists():
            return
        try:
            raw = orjson.loads(self._path.read_bytes())
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to load skill usage store {path}: {err}",
                path=self._path,
                err=exc,
            )
            return
        if not isinstance(raw, dict):
            return
        skills_map = raw.get("skills", raw)
        if not isinstance(skills_map, dict):
            return
        for key, value in skills_map.items():
            if not isinstance(key, str) or not isinstance(value, dict):
                continue
            score = value.get("score")
            last_used = value.get("last_used_at")
            total_uses = value.get("total_uses", 1)
            if (
                isinstance(score, (int, float))
                and not isinstance(score, bool)
                and isinstance(last_used, (int, float))
                and not isinstance(last_used, bool)
            ):
                self._records[self._norm(key)] = SkillUsageRecord(
                    score=max(0.0, float(score)),
                    last_used_at=float(last_used),
                    total_uses=int(total_uses) if isinstance(total_uses, int) else 1,
                )

    def _save_locked(self) -> None:
        if self._path is None:
            return
        payload = {
            "version": 1,
            "half_life_days": self._half_life_seconds / 86_400.0,
            "skills": {
                name: {
                    "score": rec.score,
                    "last_used_at": rec.last_used_at,
                    "total_uses": rec.total_uses,
                }
                for name, rec in sorted(self._records.items())
            },
        }
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._path.with_name(
                f"{self._path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            tmp_path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
            os.replace(tmp_path, self._path)
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning(
                "Failed to persist skill usage store {path}: {err}",
                path=self._path,
                err=exc,
            )

    def record_use(self, skill_name: str, *, now: float | None = None) -> float:
        """Record one invocation of *skill_name* and return its updated score."""
        key = self._norm(skill_name)
        if not key:
            return 0.0
        ts = time.time() if now is None else float(now)
        with self._lock:
            existing = self._records.get(key)
            if existing is None:
                rec = SkillUsageRecord(score=1.0, last_used_at=ts, total_uses=1)
            else:
                decayed = existing.score * decay_factor(
                    ts - existing.last_used_at,
                    half_life_seconds=self._half_life_seconds,
                )
                rec = SkillUsageRecord(
                    score=decayed + 1.0,
                    last_used_at=max(ts, existing.last_used_at),
                    total_uses=existing.total_uses + 1,
                )
            self._records[key] = rec
            self._save_locked()
            return rec.score

    def score(self, skill_name: str, *, now: float | None = None) -> float:
        """Return decayed usage score for *skill_name* at timestamp *now*."""
        key = self._norm(skill_name)
        ts = time.time() if now is None else float(now)
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                return 0.0
            return rec.score * decay_factor(
                ts - rec.last_used_at,
                half_life_seconds=self._half_life_seconds,
            )

    def scores(self, *, now: float | None = None) -> dict[str, float]:
        """Return a mapping of normalized skill name -> decayed score at *now*."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            return {
                name: rec.score
                * decay_factor(
                    ts - rec.last_used_at,
                    half_life_seconds=self._half_life_seconds,
                )
                for name, rec in self._records.items()
            }
