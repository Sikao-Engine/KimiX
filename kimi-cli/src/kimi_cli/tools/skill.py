"""Skill tool: read a skill's full SKILL.md document by name.

The system prompt lists available skills as name + description only (no file
paths). This tool lets the model fetch the full skill document on demand:
refresh ``Runtime.skills`` from its discovery roots, look the requested name up
by normalized name, and return the raw markdown of the skill's ``SKILL.md``
file. Filesystem metadata caching avoids reparsing unchanged skill directories.

When the name is empty, the tool returns the list of skills available at the
current work directory (name + description, grouped by scope), rendered the
same way :func:`kimi_cli.skill.format_skills_for_prompt` does for the system
prompt.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, Field

from kimi_cli.skill import (
    Skill,
    SkillDiscoveryCache,
    SkillRootsLoader,
    format_skills_for_prompt,
    index_skills,
    normalize_skill_name,
)
from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.result_dedup_cache import (
    DedupEntry,
    compute_text_xxh64,
    dedup_enabled,
    format_dedup_pointer,
    get_active_context_info,
    get_result_dedup_cache,
    make_runtime_scope,
    record_dedup_saved_tokens,
)
from kimi_cli.tools.skill_load_cache import SkillLoadKey, get_skill_load_cache
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

_MAX_SKILL_MD_BYTES = 65536
"""Skills whose SKILL.md exceeds this size are not inlined into the tool output.

For oversized documents the tool only reports the file path so the model can
read the file itself with the file tools."""


class Params(BaseModel):
    """Parameters for the skill tool."""

    name: str = Field(
        default="",
        description=(
            "Skill name. Leave empty to list all available skills "
            "(name + description) in the current work directory."
        ),
    )
    force: bool = Field(
        default=False,
        description=(
            "Re-read and re-emit the full SKILL.md even if it was already loaded "
            "in this context window."
        ),
    )


class SkillTool(CallableTool2[Params]):
    name: str = "skill"
    brief_description: ClassVar[str] = "Load a skill's full SKILL.md document."
    description: str = (
        "Load a skill's SKILL.md document by name. "
        "The system prompt lists the names and descriptions of available skills; "
        "call this tool to read the full skill document before using a skill. "
        "Pass an empty name to list all available skills (name + description) "
        "in the current work directory."
    )
    params: type[Params] = Params

    @staticmethod
    def _catalog_signature(
        skills: dict[str, Skill],
    ) -> tuple[tuple[str, str, str, str, str], ...]:
        return tuple(
            sorted(
                (
                    key,
                    getattr(skill, "name", key),
                    getattr(skill, "description", "") or "",
                    str(getattr(skill, "scope", "")),
                    str(getattr(skill, "skill_md_file", "")),
                )
                for key, skill in skills.items()
            )
        )

    def __init__(self, runtime: Runtime) -> None:
        super().__init__()
        self._runtime = runtime
        self._skills: dict[str, Skill] = runtime.skills
        # Track the last-seen catalog across calls: another runtime sharing
        # ``runtime.skills`` may mutate it between refreshes.
        self._known_catalog_signature = self._catalog_signature(self._skills)
        self._known_skill_names = set(self._skills.keys())
        # Lightweight runtimes used by embedders may only provide the startup
        # snapshot. Full CLI runtimes also provide a loader for dynamic discovery.
        self._skill_roots_loader: SkillRootsLoader | None = getattr(
            runtime, "skill_roots_loader", None
        )
        self._discovery_cache = SkillDiscoveryCache()

    async def _refresh_skills(self) -> None:
        if self._skill_roots_loader is None:
            return
        roots = await self._skill_roots_loader()
        skills = await self._discovery_cache.discover(roots)
        new_index = index_skills(skills)
        # Preserve the dictionary identity: subagent runtimes share this index.
        self._skills.clear()
        self._skills.update(new_index)
        new_signature = self._catalog_signature(self._skills)
        if new_signature != self._known_catalog_signature:
            prev_names = self._known_skill_names
            new_names = set(self._skills.keys())
            self._known_catalog_signature = new_signature
            self._known_skill_names = new_names
            on_change = getattr(self._runtime, "on_skills_changed", None)
            if callable(on_change):
                added = sorted(new_names - prev_names)
                removed = sorted(prev_names - new_names)
                parts: list[str] = []
                if added:
                    parts.append(f"added: {', '.join(added)}")
                if removed:
                    parts.append(f"removed: {', '.join(removed)}")
                if not parts:
                    parts.append("descriptions or paths changed")
                try:
                    on_change("; ".join(parts))
                except Exception:  # noqa: BLE001 — failure-isolated
                    pass

    def _record_skill_usage(self, skill_name: str) -> None:
        store = getattr(self._runtime, "skill_usage_store", None)
        if store is None:
            return
        try:
            store.record_use(skill_name)
        except Exception:  # noqa: BLE001 — usage tracking must never break skill load
            pass

    def _maybe_dedup_listing(self, listing: str, params: Params) -> ToolReturnValue:
        """Deduplicate identical skill listings inside an active context."""
        context_obj, turn_id, current_history_len = get_active_context_info(
            self._runtime
        )
        if context_obj is None or params.force or not dedup_enabled(self._runtime):
            return ToolOk(output=listing, brief="Listed available skills")
        try:
            session = getattr(self._runtime, "session", None)
            dedup_cache = get_result_dedup_cache(session)
            if dedup_cache is None:
                return ToolOk(output=listing, brief="Listed available skills")
            runtime_scope = make_runtime_scope(self._runtime)
            # Post-render fingerprint: the key embeds the rendered content
            # hash, so any catalog change is an automatic miss (zero staleness).
            listing_xxh = compute_text_xxh64(listing)
            key = (runtime_scope, listing_xxh)
            entry = dedup_cache.lookup(
                "skill_list",
                key,
                current_history_len=current_history_len,
            )
            if entry is not None:
                pointer = format_dedup_pointer(
                    "skill", entry, verb="listed", param_hint="force=true"
                )
                saved = record_dedup_saved_tokens(
                    session,
                    "skill",
                    original_tokens=entry.tokens,
                    pointer_text=pointer,
                )
                return ToolOk(
                    output=pointer,
                    message=(
                        f"Skill listing unchanged since turn {entry.turn} "
                        f"(deduplicated; saved ~{saved} tokens)."
                    ),
                    brief="Skill list unchanged (cached)",
                )
            from kimi_cli.utils.tokens import count_tokens

            lines_count = listing.count("\n") + (
                1 if listing and not listing.endswith("\n") else 0
            )
            dedup_cache.record(
                DedupEntry(
                    key=key,
                    namespace="skill_list",
                    runtime_scope=runtime_scope,
                    content_xxh64=listing_xxh,
                    turn=dedup_cache.turn_number(turn_id),
                    history_len=current_history_len or 0,
                    lines=lines_count,
                    bytes_count=len(listing.encode("utf-8", errors="replace")),
                    tokens=count_tokens(listing),
                )
            )
        except Exception:  # noqa: BLE001 — dedup must never break skill listing
            pass
        return ToolOk(output=listing, brief="Listed available skills")

    async def __call__(self, params: Params) -> ToolReturnValue:
        await self._refresh_skills()
        if not params.name.strip():
            usage_store = getattr(self._runtime, "skill_usage_store", None)
            usage_scores = usage_store.scores() if usage_store is not None else None
            llm = getattr(self._runtime, "llm", None)
            max_ctx = getattr(llm, "max_context_size", None) if llm is not None else None
            listing = format_skills_for_prompt(
                self._skills.values(),
                max_context_size=max_ctx,
                usage_scores=usage_scores,
            )
            return self._maybe_dedup_listing(listing, params)
        skill = self._skills.get(normalize_skill_name(params.name))
        if skill is None:
            available = ", ".join(sorted(s.name for s in self._skills.values())) or "(none)"
            return ToolError(
                output="",
                message=(
                    f'Skill "{params.name}" does not exist. '
                    f"Available skills: {available}"
                ),
                brief="Skill not found",
            )
        path = str(skill.skill_md_file)
        try:
            stat = await skill.skill_md_file.stat()
        except OSError:
            stat = None
        session = getattr(self._runtime, "session", None)
        cache = get_skill_load_cache(session)
        context_obj, turn_id, current_history_len = get_active_context_info(
            self._runtime
        )
        runtime_scope = make_runtime_scope(self._runtime)
        dedup_cache = get_result_dedup_cache(session)
        mtime_ns = 0
        size = 0
        if stat is not None:
            raw_mtime_ns = getattr(stat, "st_mtime_ns", None)
            if isinstance(raw_mtime_ns, int):
                mtime_ns = raw_mtime_ns
            else:
                try:
                    mtime_ns = int(float(getattr(stat, "st_mtime", 0.0)) * 1_000_000_000)
                except (TypeError, ValueError):
                    mtime_ns = 0
            raw_size = getattr(stat, "st_size", 0)
            size = int(raw_size) if isinstance(raw_size, (int, float)) else 0
        # Runtime identity + scope label keep parent and subagent contexts
        # separate even though they share the parent Session object.
        scope_label = getattr(self._runtime, "subagent_id", None)
        if not isinstance(scope_label, str) or not scope_label:
            scope_label = str(getattr(self._runtime, "role", "") or "root")
        cache_key: SkillLoadKey = (
            id(self._runtime),
            scope_label,
            normalize_skill_name(skill.name),
            mtime_ns,
            size,
        )
        if (
            not params.force
            and dedup_enabled(self._runtime)
            and stat is not None
            and cache is not None
            and cache_key in cache
        ):
            cached = cache.get(cache_key)
            cached_entry = cached if isinstance(cached, DedupEntry) else None
            stale = (
                cached_entry is not None
                and context_obj is not None
                and current_history_len is not None
                and cached_entry.history_len > max(0, current_history_len)
            )
            if stale:
                cache.pop(cache_key, None)
            else:
                self._record_skill_usage(skill.name)
                pointer = (
                    f'Skill "{skill.name}" is already loaded in this context at {path} '
                    "(unchanged); reuse the earlier Skill content or pass force=true "
                    "to re-read and re-emit it."
                )
                if cached_entry is not None:
                    record_dedup_saved_tokens(
                        session,
                        "skill",
                        original_tokens=cached_entry.tokens,
                        pointer_text=pointer,
                        files_retrieved=[path],
                    )
                return ToolOk(
                    output=pointer,
                    brief=f"Skill already loaded: {skill.name}",
                )
        if stat is not None and stat.st_size > _MAX_SKILL_MD_BYTES:
            self._record_skill_usage(skill.name)
            return ToolOk(
                output=(
                    f'The skill document is too long '
                    f"({stat.st_size} bytes, limit {_MAX_SKILL_MD_BYTES} bytes), "
                    f"so its content is not returned here. "
                    f"Read the file yourself if you need it: {path}"
                ),
                brief=f"Skill document too long: {skill.name}",
            )
        try:
            content = await skill.skill_md_file.read_text(
                encoding="utf-8", errors="replace"
            )
        except OSError as exc:
            return ToolError(
                output="",
                message=(
                    f'Failed to read the SKILL.md document of skill "{skill.name}": {exc}'
                    f" (file path: {path})"
                ),
                brief="Skill document unreadable",
            )
        output = f"Skill file path: {path}\n\n{content}"
        if cache is not None and stat is not None:
            try:
                from kimi_cli.utils.tokens import count_tokens

                lines_count = output.count("\n") + (
                    1 if output and not output.endswith("\n") else 0
                )
                turn = (
                    dedup_cache.turn_number(turn_id)
                    if dedup_cache is not None
                    else 0
                )
                cache[cache_key] = DedupEntry(
                    key=cache_key,
                    namespace="skill",
                    runtime_scope=runtime_scope,
                    content_xxh64=compute_text_xxh64(content),
                    turn=turn,
                    history_len=current_history_len or 0,
                    lines=lines_count,
                    bytes_count=len(output.encode("utf-8", errors="replace")),
                    tokens=count_tokens(output),
                    canonical_path=path,
                    meta={"skill": skill.name},
                )
                if len(cache) > 512:
                    for old_key in list(cache)[:128]:
                        cache.pop(old_key, None)
            except Exception:  # noqa: BLE001 — cache must never break skill load
                pass
        self._record_skill_usage(skill.name)
        return ToolOk(
            output=output,
            brief=f"Loaded skill: {skill.name} ({path})",
        )
