"""Idle / PostCompact / SessionEnd cross-session memory extractor.

Distills durable cross-session notes (user preferences, standing conventions,
architectural decisions, verified solutions) from conversation history or
compaction summaries into :class:`kimi_cli.memory.store.MemoryStore`.

Design invariants:
- Failure-isolated: extraction never raises into the caller or blocks shutdown.
- Fast deterministic extraction works completely offline with zero LLM latency;
  can run safely in ``PostCompact`` and ``SessionEnd`` hooks.
- Deduplication is guaranteed by :meth:`MemoryStore.save`.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any

import regex as re
import xxhash

from kimi_cli.memory.store import (
    MemoryItem,
    MemoryKind,
    MemoryScope,
    MemoryStore,
    capture_dep_fingerprints,
)
from kimi_cli.soul.jsonl_search import extract_text_from_content
from kimi_cli.utils.logging import logger
from kosong.message import Message

_MAX_CANDIDATE_CHARS = 280
_PREFERENCE_RE = re.compile(
    r"(?i)\b(?:always use|never use|prefer|do not use|don't use|remember that|my preference|from now on)\b"
    r"|(?:始终使用|不要使用|以后都|记住|偏好)"
)
_DECISION_RE = re.compile(
    r"(?i)\b(?:decided to|decision:|chosen over|we will use|architecture:|convention:|invariant:)\b"
    r"|(?:决定采用|约定|架构决策)"
)
_SOLUTION_RE = re.compile(
    r"(?i)\b(?:root cause|fixed by|solution:|workaround:|resolved by)\b"
    r"|(?:根因|解决方案|修复方式)"
)


class MemoryExtractor:
    """Extract durable cross-session memories from conversation messages or summaries."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        project_key: str = "",
        session_id: str = "",
        max_items_per_run: int = 8,
    ) -> None:
        self._store = store
        self._project_key = project_key
        self._session_id = session_id
        self._max_items_per_run = max_items_per_run
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        # Reusable skill/recipe candidates extracted from verified
        # multi-step solutions (never written to .agents/skills without an
        # explicit user /skill-save).
        self.solution_candidates: list[dict[str, Any]] = []

    def extract_from_texts(
        self,
        entries: Sequence[tuple[str, str]],
        *,
        scope: MemoryScope = "project",
    ) -> list[MemoryItem]:
        """Synchronously extract durable memories from ``(role, text)`` pairs.

        Never raises; returns the list of newly saved/updated items.
        """
        saved: list[MemoryItem] = []
        try:
            for role, raw_text in entries:
                if len(saved) >= self._max_items_per_run:
                    break
                if not raw_text or not raw_text.strip():
                    continue
                # Strip fenced code blocks and system-reminder tags
                cleaned_body = re.sub(r"```[\s\S]*?```", "", raw_text)
                cleaned_body = re.sub(
                    r"<system-reminder>[\s\S]*?</system-reminder>", "", cleaned_body
                )
                for raw_line in cleaned_body.splitlines():
                    if len(saved) >= self._max_items_per_run:
                        break
                    line = raw_line.strip().lstrip("-*•# ").strip()
                    if len(line) < 16 or len(line) > _MAX_CANDIDATE_CHARS:
                        continue
                    if line.endswith("?"):
                        continue
                    kind: MemoryKind | None = None
                    importance = 1.0
                    if role == "user" and _PREFERENCE_RE.search(line):
                        kind = "preference"
                        importance = 1.3
                    elif _DECISION_RE.search(line):
                        kind = "decision"
                        importance = 1.2
                    elif _SOLUTION_RE.search(line):
                        kind = "solution"
                        importance = 1.1
                    if kind is None:
                        continue
                    item = self._store.save(
                        line,
                        kind=kind,
                        scope=scope,
                        project_key=self._project_key,
                        tags=[kind, role],
                        source_session_id=self._session_id,
                        importance=importance,
                    )
                    saved.append(item)
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning("Memory extraction failed: {err}", err=exc)
        return saved

    def extract_from_messages(
        self,
        messages: Sequence[Message],
        *,
        scope: MemoryScope = "project",
    ) -> list[MemoryItem]:
        pairs: list[tuple[str, str]] = []
        for msg in messages:
            if msg.role not in ("user", "assistant"):
                continue
            text = extract_text_from_content(msg.content)
            if text.strip():
                pairs.append((msg.role, text))
        return self.extract_from_texts(pairs, scope=scope)

    # ── Evidence-linked structured extraction ─────────────────────

    @staticmethod
    def _ws_get(obj: Any, name: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(name, default)
        return getattr(obj, name, default)

    def _save_structured(
        self,
        content: str,
        *,
        kind: MemoryKind,
        tags: Sequence[str],
        derived_from: Sequence[str] = (),
        work_dir: str | Any | None = None,
        confidence: float = 1.0,
        last_verified: float | None = None,
        importance: float = 1.2,
        source_session_id: str | None = None,
        dep_fingerprints: Mapping[str, str] | None = None,
        ttl_seconds: float | None = None,
        scope: MemoryScope = "project",
    ) -> MemoryItem | None:
        try:
            now = time.time()
            item = self._store.save(
                content,
                kind=kind,
                scope=scope,
                project_key=self._project_key,
                tags=list(tags),
                source_session_id=(
                    source_session_id if source_session_id is not None else self._session_id
                ),
                importance=importance,
                derived_from=list(derived_from),
                last_verified=last_verified if last_verified is not None else now,
                confidence=confidence,
                ttl_seconds=ttl_seconds,
                dep_fingerprints=dep_fingerprints,
                work_dir=work_dir,
            )
            return item
        except Exception as exc:  # noqa: BLE001 — extraction is failure-isolated
            logger.warning("Structured memory save failed: {err}", err=exc)
            return None

    def _register_solution_candidate(
        self,
        *,
        goal: str,
        content: str,
        commands: Sequence[str],
        files: Sequence[str],
        memory_id: str,
        source_session_id: str | None = None,
    ) -> None:
        """Record a reusable skill/recipe candidate (never auto-promoted)."""
        try:
            clean_commands = [c.strip() for c in commands if isinstance(c, str) and c.strip()]
            clean_files = [f.strip() for f in files if isinstance(f, str) and f.strip()]
            if not clean_commands and not clean_files:
                return
            signature = "|".join(clean_commands) + "::" + ",".join(sorted(clean_files))
            digest = xxhash.xxh64(signature.encode("utf-8", errors="replace")).hexdigest()[:12]
            if any(c.get("candidate_id") == f"skc_{digest}" for c in self.solution_candidates):
                return
            slug_source = (goal or "verified-fix").strip().lower()
            slug = re.sub(r"[^a-z0-9]+", "-", slug_source).strip("-")[:48] or "verified-fix"
            self.solution_candidates.append(
                {
                    "candidate_id": f"skc_{digest}",
                    "name": slug,
                    "description": content[:500],
                    "commands": clean_commands,
                    "files": clean_files,
                    "memory_id": memory_id,
                    "source_session_id": (
                        source_session_id if source_session_id is not None else self._session_id
                    ),
                    "created_at": time.time(),
                }
            )
        except Exception:  # noqa: BLE001
            pass

    def extract_from_working_state(
        self,
        working_state: Any,
        *,
        env_recon: Any = None,
        work_dir: str | Any | None = None,
        verified_only: bool = False,
        source_session_id: str | None = None,
    ) -> list[MemoryItem]:
        """Extract evidence-linked memories from a :class:`WorkingStateStore`.

        * confirmed facts → ``kind="fact"`` (confidence 1.0, verified now)
        * verified bug fixes / solutions → ``kind="solution"`` with
          ``derived_from=[changed_files..., check_artifact_id...]`` and file
          dependency fingerprints so later edits invalidate the memory
        * verified build/test/format commands from ``env_recon`` →
          ``kind="convention"``

        ``verified_only=True`` (subagent completion) skips prose/facts and
        stores only verified solutions.  Never raises.
        """
        saved: list[MemoryItem] = []
        if working_state is None:
            return saved
        try:
            base = work_dir if work_dir is not None else self._ws_get(
                working_state, "work_dir", None
            )
            now = time.time()
            goal = str(self._ws_get(working_state, "goal", "") or "").strip()
            changed_raw = self._ws_get(working_state, "changed_files", {}) or {}
            changed_files: dict[str, dict[str, Any]] = {}
            if isinstance(changed_raw, Mapping):
                for path, entry in changed_raw.items():
                    if (
                        isinstance(path, str) and path.strip()
                        and isinstance(entry, Mapping)
                        and entry.get("verification_status") == "verified"
                    ):
                        changed_files[path.strip()] = dict(entry)
            checks_raw = self._ws_get(working_state, "checks", []) or []
            checks: list[dict[str, Any]] = [
                dict(c) for c in checks_raw if isinstance(c, Mapping)
            ]

            # A task-level pass cannot identify which files a recipe verified.
            passing_checks: list[dict[str, Any]] = []
            for check in checks:
                if not check.get("passed") or not check.get("cmd") or check.get("stale"):
                    continue
                versions = check.get("file_versions") or {}
                if any(
                    path in changed_files and changed_files[path]["edit_revision"] == version
                    for path, version in versions.items()
                ):
                    passing_checks.append(check)

            # 1) Verified solution / bug fix (kind="solution").
            if changed_files:
                files = sorted(changed_files.keys())
                cmds = list(
                    dict.fromkeys(
                        str(c.get("cmd") or "").strip()
                        for c in passing_checks
                        if str(c.get("cmd") or "").strip()
                    )
                )
                artifact_refs = list(
                    dict.fromkeys(
                        str(c.get("artifact_id"))
                        for c in passing_checks
                        if isinstance(c.get("artifact_id"), str)
                        and str(c.get("artifact_id")).strip()
                    )
                )
                # Include artifact refs recorded on changed files as well.
                for entry in changed_files.values():
                    art = entry.get("diff_artifact_id")
                    if isinstance(art, str) and art.strip() and art not in artifact_refs:
                        artifact_refs.append(art.strip())
                derived = [*files, *artifact_refs]
                dep_fps = capture_dep_fingerprints(base, files)
                goal_part = f". Goal: {goal[:200]}" if goal else ""
                cmd_part = (
                    "; verified by: "
                    + ", ".join(f"`{c[:160]}`" for c in cmds[:3])
                    if cmds
                    else "; verified by passing checks"
                )
                content = (
                    f"Verified solution: modified {', '.join(files[:6])}"
                    f"{goal_part}{cmd_part}"
                )
                if cmds:
                    content += ". Recipe: " + " ; ".join(cmds[:3])
                item = self._save_structured(
                    content,
                    kind="solution",
                    tags=["solution", "verified", "recipe" if cmds else "fix"],
                    derived_from=derived,
                    work_dir=base,
                    confidence=1.0,
                    last_verified=now,
                    importance=1.4,
                    source_session_id=source_session_id,
                    dep_fingerprints=dep_fps,
                )
                if item is not None:
                    saved.append(item)
                    if cmds and files:
                        self._register_solution_candidate(
                            goal=goal,
                            content=content,
                            commands=cmds,
                            files=files,
                            memory_id=item.id,
                            source_session_id=source_session_id,
                        )

            if verified_only:
                return saved

            # 2) Confirmed facts (kind="fact").
            facts_raw = self._ws_get(working_state, "facts_confirmed", []) or []
            for fact in facts_raw:
                if len(saved) >= self._max_items_per_run:
                    break
                if not isinstance(fact, Mapping):
                    continue
                statement = str(fact.get("statement") or "").strip()
                evidence = str(fact.get("evidence_ref") or "").strip()
                if len(statement) < 8:
                    continue
                item = self._save_structured(
                    statement[:280],
                    kind="fact",
                    tags=["verified", "working_state"],
                    derived_from=[evidence] if evidence else [],
                    work_dir=base,
                    confidence=1.0,
                    last_verified=now,
                    importance=1.1,
                    source_session_id=source_session_id,
                )
                if item is not None:
                    saved.append(item)

            # 3) Verified build/test/format commands from env_recon.json.
            if env_recon is not None:
                saved.extend(
                    self.extract_from_env_recon(
                        env_recon,
                        work_dir=base,
                        source_session_id=source_session_id,
                        _remaining=max(0, self._max_items_per_run - len(saved)),
                    )
                )
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning("Working-state memory extraction failed: {err}", err=exc)
        return saved

    def extract_from_env_recon(
        self,
        env_recon: Any,
        *,
        work_dir: str | Any | None = None,
        source_session_id: str | None = None,
        _remaining: int | None = None,
    ) -> list[MemoryItem]:
        """Store verified build/test/format commands from env reconnaissance."""
        saved: list[MemoryItem] = []
        try:
            from pathlib import Path

            now = time.time()
            base = Path(str(work_dir)) if work_dir is not None and str(work_dir).strip() else None
            manifest_refs: list[str] = []
            for name in ("pyproject.toml", "package.json", ".kimix/config.json"):
                if base is not None:
                    if (base / name).is_file():
                        manifest_refs.append(name)
                else:
                    manifest_refs.append(name)
            dep_fps = capture_dep_fingerprints(base, manifest_refs) if base is not None else {}

            def _as_list(raw: Any) -> list[str]:
                if isinstance(raw, str) and raw.strip():
                    return [raw.strip()]
                if isinstance(raw, (list, tuple)):
                    return [str(x).strip() for x in raw if isinstance(x, str) and x.strip()]
                return []

            remaining = self._max_items_per_run if _remaining is None else max(0, _remaining)
            test_cmds = _as_list(self._ws_get(env_recon, "test_commands", []))
            for cmd in test_cmds[:3]:
                if remaining <= 0:
                    break
                item = self._save_structured(
                    f"Verified test command for this repository: {cmd[:240]}",
                    kind="convention",
                    tags=["env_recon", "test", "verified"],
                    derived_from=manifest_refs,
                    work_dir=base,
                    confidence=1.0,
                    last_verified=now,
                    importance=1.15,
                    source_session_id=source_session_id,
                    dep_fingerprints=dep_fps,
                )
                if item is not None:
                    saved.append(item)
                    remaining -= 1
            fmt_raw = self._ws_get(env_recon, "format_commands", {}) or {}
            if isinstance(fmt_raw, Mapping):
                for ext, cmd in list(fmt_raw.items())[:4]:
                    if remaining <= 0:
                        break
                    if not isinstance(ext, str) or not isinstance(cmd, str):
                        continue
                    if not cmd.strip():
                        continue
                    item = self._save_structured(
                        f"Verified formatter for {ext}: {cmd.strip()[:200]}",
                        kind="convention",
                        tags=["env_recon", "format", "verified"],
                        derived_from=manifest_refs,
                        work_dir=base,
                        confidence=1.0,
                        last_verified=now,
                        importance=1.0,
                        source_session_id=source_session_id,
                        dep_fingerprints=dep_fps,
                    )
                    if item is not None:
                        saved.append(item)
                        remaining -= 1
        except Exception as exc:  # noqa: BLE001 — failure-isolated
            logger.warning("Env recon memory extraction failed: {err}", err=exc)
        return saved

    def schedule_background_extraction(
        self,
        messages: Sequence[Message],
        *,
        scope: MemoryScope = "project",
    ) -> asyncio.Task[list[MemoryItem]] | None:
        """Run memory extraction in a worker thread without blocking the event loop."""
        snapshot = list(messages)
        if not snapshot:
            return None

        async def _run() -> list[MemoryItem]:
            return await asyncio.to_thread(
                self.extract_from_messages, snapshot, scope=scope
            )

        task = asyncio.create_task(_run(), name="kimix-memory-extract")
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)
        return task

    async def flush(self, *, timeout: float = 3.0) -> None:
        """Await any pending background extraction tasks cleanly."""
        if not self._bg_tasks:
            return
        tasks = list(self._bg_tasks)
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout,
            )
        except TimeoutError:
            for t in tasks:
                if not t.done():
                    t.cancel()
