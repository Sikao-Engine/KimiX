"""Session-end memory extraction & reusable-solution candidates.

``finalize_session_memories(soul)`` is the single shared helper invoked by
every session-end surface:

* CLI exit (``kimi_cli/cli/__init__.py``)
* SDK ``Session.close()`` / pre-restart (``kimi_agent_sdk/_session.py``)
* Web server close + per-turn completion (``kimix/server/session_manager.py``)
* Subagent completion (``kimi_cli/subagents/runner.py``, verified solutions
  only, scoped to ``source_session_id=agent_id``)

The helper is strictly failure-isolated with a short timeout so closing a
session never blocks or crashes.  Re-running it on unchanged history/state is
a no-op (a signature is remembered on the soul).

It also persists reusable skill/recipe *candidates* to
``<session.dir>/skill_candidates.json``.  Candidates are never written to
``.agents/skills/`` silently — promotion happens only through the explicit
``/skill-save`` slash command.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import orjson
import regex as re
import xxhash

from kimi_cli.memory.store import normalize_project_key
from kimi_cli.utils.io import atomic_write_bytes
from kimi_cli.utils.logging import logger

__all__ = [
    "SKILL_CANDIDATES_FILENAME",
    "MemoryProvider",
    "finalize_repomem_candidates",
    "finalize_session_memories",
    "load_skill_candidates",
    "promote_skill_candidate",
    "save_skill_candidates",
    "skill_candidates_path",
]

SKILL_CANDIDATES_FILENAME = "skill_candidates.json"


# ---------------------------------------------------------------------------
# Skill / recipe candidates
# ---------------------------------------------------------------------------


def skill_candidates_path(session_dir: str | Path) -> Path:
    return Path(str(session_dir)) / SKILL_CANDIDATES_FILENAME


def load_skill_candidates(session_dir: str | Path | None) -> list[dict[str, Any]]:
    """Load persisted solution/skill candidates (failure-isolated)."""
    if session_dir is None:
        return []
    try:
        path = skill_candidates_path(session_dir)
        if not path.is_file():
            return []
        data = orjson.loads(path.read_bytes())
        if isinstance(data, Mapping):
            data = data.get("candidates")
        if not isinstance(data, list):
            return []
        return [dict(item) for item in data if isinstance(item, Mapping)]
    except Exception:  # noqa: BLE001
        return []


def save_skill_candidates(
    session_dir: str | Path | None,
    candidates: Sequence[Mapping[str, Any]],
) -> Path | None:
    """Merge + atomically persist solution candidates; returns the path."""
    if session_dir is None:
        return None
    try:
        existing = load_skill_candidates(session_dir)
        by_id: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for item in existing:
            cid = str(item.get("candidate_id") or "").strip()
            if not cid:
                continue
            by_id[cid] = dict(item)
            order.append(cid)
        for item in candidates:
            if not isinstance(item, Mapping):
                continue
            cid = str(item.get("candidate_id") or "").strip()
            if not cid:
                continue
            if cid not in by_id:
                order.append(cid)
            by_id[cid] = dict(item)
        merged = [by_id[cid] for cid in order if cid in by_id]
        if not merged and not candidates:
            return None
        path = skill_candidates_path(session_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = orjson.dumps(
            {"version": 1, "candidates": merged}, option=orjson.OPT_INDENT_2
        )
        atomic_write_bytes(path, payload)
        return path
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to persist skill candidates: {err}", err=exc)
        return None


def promote_skill_candidate(
    session_dir: str | Path | None,
    work_dir: str | Path | None,
    candidate_id: str | None = None,
) -> tuple[Path | None, str]:
    """Write one explicit user-approved candidate to ``.agents/skills/``.

    Only the ``/skill-save`` slash command calls this — extraction itself never
    writes skills.  Returns ``(created_path_or_none, message)``.
    """
    if work_dir is None:
        return None, "No workspace directory available."
    candidates = load_skill_candidates(session_dir)
    if not candidates:
        return None, "No saved solution candidates for this session."
    chosen: dict[str, Any] | None = None
    if candidate_id:
        for item in candidates:
            if str(item.get("candidate_id")) == candidate_id:
                chosen = item
                break
        if chosen is None:
            return None, f"Solution candidate `{candidate_id}` was not found."
    else:
        chosen = candidates[-1]
    try:
        raw_name = str(chosen.get("name") or "verified-fix").strip().lower()
        slug = re.sub(r"[^a-z0-9]+", "-", raw_name).strip("-")[:48] or "verified-fix"
        description = " ".join(str(chosen.get("description") or "").split())[:300]
        commands = [
            str(c).strip()
            for c in (chosen.get("commands") or [])
            if isinstance(c, str) and c.strip()
        ]
        files = [
            str(f).strip()
            for f in (chosen.get("files") or [])
            if isinstance(f, str) and f.strip()
        ]
        content = [
            "---",
            f"name: {slug}",
            f"description: {description or 'Verified multi-step solution recipe.'}",
            "---",
            "",
            f"# {slug}",
            "",
            description or "Verified multi-step solution recipe.",
            "",
        ]
        if commands:
            content.append("## Recipe")
            content.extend(f"- `{cmd}`" for cmd in commands)
            content.append("")
        if files:
            content.append("## Modified files")
            content.extend(f"- `{path}`" for path in files)
            content.append("")
        target = Path(str(work_dir)) / ".agents" / "skills" / slug / "SKILL.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(content), encoding="utf-8")
        return target, f"Saved skill `{slug}` to {target}."
    except Exception as exc:  # noqa: BLE001
        return None, f"Failed to save skill candidate: {exc}"


# ---------------------------------------------------------------------------
# Session-end finalization
# ---------------------------------------------------------------------------


def _resolve_runtime(soul: Any) -> Any | None:
    runtime = getattr(soul, "_runtime", None)
    if runtime is None:
        runtime = getattr(soul, "runtime", None)
    return runtime


def _loop_control_of(soul: Any) -> Any | None:
    lc = getattr(soul, "_loop_control", None)
    if lc is not None:
        return lc
    runtime = _resolve_runtime(soul)
    config = getattr(runtime, "config", None)
    return getattr(config, "loop_control", None)


def _resolve_extractor(
    soul: Any, *, source_session_id: str | None = None
) -> tuple[Any | None, Any | None]:
    """Build a MemoryExtractor bound to the soul's runtime memory store."""
    try:
        from kimi_cli.memory.extractor import MemoryExtractor

        runtime = _resolve_runtime(soul)
        if runtime is None:
            return None, None
        session = getattr(runtime, "session", None)
        if session is None:
            return None, None
        store = getattr(runtime, "memory_store", None)
        if store is None:
            getter = getattr(soul, "_get_memory_extractor", None)
            if callable(getter):
                existing = getter()
                if existing is not None:
                    store = getattr(existing, "_store", None)
        if store is None:
            # No memory store attached to this runtime (synthetic/test runtime
            # or store initialization failed at startup): skip rather than
            # opening a default ``~/.kimi/memory.db`` implicitly.
            return None, None
        work_dir = getattr(session, "work_dir", None)
        project_key = normalize_project_key(
            str(work_dir) if work_dir is not None else None
        )
        session_id = (
            source_session_id
            if source_session_id is not None
            else str(getattr(session, "id", "") or "")
        )
        extractor = MemoryExtractor(
            store,
            project_key=project_key,
            session_id=session_id,
        )
        return extractor, session
    except Exception as exc:  # noqa: BLE001
        logger.debug("Failed to build memory extractor: {err}", err=exc)
        return None, None


def _load_cached_env_recon(work_dir: Any) -> Any | None:
    try:
        from kimi_cli.repo.env_recon import load_cached_env_recon

        if work_dir is None:
            return None
        return load_cached_env_recon(str(work_dir))
    except Exception:  # noqa: BLE001
        return None


def _history_signature(
    history: Sequence[Any],
    working_state: Any,
    *,
    verified_only: bool,
    source_session_id: str | None,
) -> tuple[Any, ...]:
    tail = ""
    try:
        if history:
            last = history[-1]
            extract_text = getattr(last, "extract_text", None)
            tail = extract_text(" ") if callable(extract_text) else str(last)
    except Exception:
        tail = ""
    tail_hash = xxhash.xxh64(str(tail).encode("utf-8", errors="replace")).hexdigest()
    ws_sig: tuple[Any, ...] = (0, 0, 0)
    if working_state is not None:
        try:
            ws_sig = (
                round(float(getattr(working_state, "updated_at", 0.0) or 0.0), 3),
                len(getattr(working_state, "changed_files", {}) or {}),
                len(getattr(working_state, "checks", []) or []),
            )
        except Exception:
            ws_sig = (0, 0, 0)
    return (len(history), tail_hash, ws_sig, bool(verified_only), source_session_id or "")


def _soul_work_dir(soul: Any, runtime: Any | None = None) -> Any | None:
    runtime = runtime if runtime is not None else _resolve_runtime(soul)
    session = getattr(runtime, "session", None) if runtime is not None else None
    work_dir = getattr(session, "work_dir", None) if session is not None else None
    if work_dir is None:
        work_dir = getattr(soul, "work_dir", None)
    if work_dir is None:
        s_session = getattr(soul, "session", None) or getattr(soul, "_session", None)
        work_dir = getattr(s_session, "work_dir", None) if s_session is not None else None
    return work_dir


class MemoryProvider:
    """Lightweight convergence facade for RepoMem (Git project knowledge) and
    ``MemoryStore`` (global preferences / archive / non-Git sessions).

    All RepoMem git/SQLite work runs in worker threads with short timeouts and
    complete failure isolation.  Never creates a RepoMem DB during retrieval.
    """

    @staticmethod
    def repomem_db_path(work_dir: Any) -> Path | None:
        if work_dir is None:
            return None
        try:
            from kimix.memory.worker import existing_repomem_db_path

            return existing_repomem_db_path(work_dir)
        except Exception:
            return None

    @staticmethod
    def resolve_memory_store(runtime: Any) -> Any | None:
        if runtime is None:
            return None
        return getattr(runtime, "memory_store", None)

    async def retrieve_repomem(
        self,
        work_dir: Any,
        query: str,
        *,
        recent_files: Sequence[str] | None = None,
        mode: str = "fresh_only",
        top_k: int = 5,
        max_tokens: int = 350,
        timeout: float = 2.0,
    ) -> str | None:
        if mode == "off" or work_dir is None or not query.strip():
            return None
        if self.repomem_db_path(work_dir) is None:
            return None
        files = list(recent_files or [])

        def _run() -> str | None:
            from kimix.memory.worker import query_repomem_reminder

            return query_repomem_reminder(
                work_dir,
                query,
                recent_files=files,
                mode=mode,
                top_k=top_k,
                max_tokens=max_tokens,
            )

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_run), timeout=max(0.05, float(timeout))
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — retrieval is best-effort
            logger.debug("RepoMem retrieval failed/timed out: {err}", err=exc)
            return None

    async def record_negative_feedback(
        self,
        work_dir: Any,
        paths: Sequence[str],
        *,
        signal: str = "test_failed",
        note: str = "",
        timeout: float = 3.0,
    ) -> int:
        path_list = [str(p) for p in (paths or []) if str(p or "").strip()]
        if work_dir is None or not path_list or self.repomem_db_path(work_dir) is None:
            return 0

        def _run() -> int:
            from kimix.memory.worker import record_negative_feedback_for_paths

            return int(
                record_negative_feedback_for_paths(
                    work_dir, path_list, signal=signal, note=note
                )
                or 0
            )

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_run), timeout=max(0.05, float(timeout))
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — feedback is best-effort
            logger.debug("RepoMem negative feedback failed/timed out: {err}", err=exc)
            return 0


async def finalize_repomem_candidates(soul: Any, *, timeout: float = 3.0) -> int:
    """Distill zero-LLM heuristic RepoMem ``draft`` candidates at session end.

    Bounded by ``timeout`` seconds, failure-isolated, and gated by
    ``loop_control.repomem_auto_distill_mode == "heuristic"``.
    Returns the number of newly created draft memory IDs (0 on skip/failure).
    """
    if soul is None:
        return 0
    try:
        lc = _loop_control_of(soul)
        mode = (
            getattr(lc, "repomem_auto_distill_mode", "heuristic")
            if lc is not None
            else "heuristic"
        )
        if mode != "heuristic":
            return 0
        runtime = _resolve_runtime(soul)
        work_dir = _soul_work_dir(soul, runtime)
        if work_dir is None:
            return 0
        working_state = getattr(soul, "_working_state_store", None)
        if working_state is None and runtime is not None:
            working_state = getattr(runtime, "working_state_store", None)
        session = getattr(runtime, "session", None) if runtime is not None else None
        session_id = (
            str(
                (getattr(session, "id", None) if session is not None else None)
                or getattr(soul, "session_id", "")
                or ""
            )
            or None
        )

        def _run() -> list[str]:
            from kimix.memory.distill import distill_working_state_drafts

            return list(
                distill_working_state_drafts(
                    work_dir,
                    working_state,
                    session_id=session_id,
                )
                or []
            )

        ids = await asyncio.wait_for(
            asyncio.to_thread(_run), timeout=max(0.05, float(timeout))
        )
        return len(ids)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — never break session close
        logger.debug("RepoMem candidate finalization failed/timed out: {err}", err=exc)
        return 0


async def finalize_session_memories(
    soul: Any,
    *,
    timeout: float = 4.0,
    verified_only: bool = False,
    source_session_id: str | None = None,
) -> int:
    """Extract durable memories at session end (failure-isolated, bounded).

    Existing ``MemoryStore`` extraction semantics and return counts are
    unchanged.  When ``work_dir`` is a Git repo that ALREADY has a RepoMem DB,
    heuristic RepoMem draft candidates are also finalized failure-isolated
    without affecting the returned ``MemoryStore`` count.
    """
    saved = await _finalize_session_memories_inner(
        soul,
        timeout=timeout,
        verified_only=verified_only,
        source_session_id=source_session_id,
    )
    try:
        runtime = _resolve_runtime(soul) if soul is not None else None
        work_dir = _soul_work_dir(soul, runtime) if soul is not None else None
        if work_dir is not None and MemoryProvider.repomem_db_path(work_dir) is not None:
            await finalize_repomem_candidates(soul, timeout=min(float(timeout), 2.0))
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — never break session close
        logger.debug("Automatic RepoMem finalization skipped: {err}", err=exc)
    return saved


async def _finalize_session_memories_inner(
    soul: Any,
    *,
    timeout: float = 4.0,
    verified_only: bool = False,
    source_session_id: str | None = None,
) -> int:
    """Extract durable memories at session end (failure-isolated, bounded).

    Returns the number of saved/updated memory items (0 on any failure).  Never
    raises and never blocks the caller longer than *timeout* seconds.
    """
    if soul is None:
        return 0
    try:
        lc = _loop_control_of(soul)
        if lc is not None and not getattr(lc, "memory_extraction_enabled", True):
            return 0
        extractor, session = _resolve_extractor(
            soul, source_session_id=source_session_id
        )
        if extractor is None or session is None:
            return 0
        context = getattr(soul, "_context", None)
        history = list(getattr(context, "history", []) or []) if context is not None else []
        working_state = getattr(soul, "_working_state_store", None)
        work_dir = getattr(session, "work_dir", None)
        session_dir = getattr(session, "dir", None)
        signature = _history_signature(
            history,
            working_state,
            verified_only=verified_only,
            source_session_id=source_session_id,
        )
        if getattr(soul, "_last_memory_finalize_signature", None) == signature:
            return 0

        def _run() -> tuple[int, list[dict[str, Any]]]:
            saved = 0
            try:
                if not verified_only and history:
                    saved += len(extractor.extract_from_messages(history))
            except Exception as exc:  # noqa: BLE001
                logger.debug("Prose memory extraction failed: {err}", err=exc)
            if working_state is not None:
                try:
                    env = _load_cached_env_recon(work_dir)
                    saved += len(
                        extractor.extract_from_working_state(
                            working_state,
                            env_recon=env,
                            work_dir=work_dir,
                            verified_only=verified_only,
                            source_session_id=source_session_id,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Working-state memory extraction failed: {err}", err=exc)
            return saved, list(getattr(extractor, "solution_candidates", []) or [])

        try:
            saved, candidates = await asyncio.wait_for(
                asyncio.to_thread(_run), timeout=max(0.05, float(timeout))
            )
        except TimeoutError:
            logger.warning(
                "Session-end memory extraction timed out after {timeout}s",
                timeout=timeout,
            )
            return 0
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 — never break close
            logger.warning("Session-end memory extraction failed: {err}", err=exc)
            return 0
        if candidates and session_dir is not None:
            try:
                await asyncio.to_thread(save_skill_candidates, session_dir, candidates)
            except Exception:
                pass
        try:
            setattr(soul, "_last_memory_finalize_signature", signature)
        except Exception:
            pass
        return int(saved)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — failure-isolated
        logger.warning("Session-end memory finalization failed: {err}", err=exc)
        return 0
