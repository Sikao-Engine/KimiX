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


class SkillTool(CallableTool2[Params]):
    name: str = "skill"
    description: str = (
        "Load a skill's SKILL.md document by name. "
        "The system prompt lists the names and descriptions of available skills; "
        "call this tool to read the full skill document before using a skill. "
        "Pass an empty name to list all available skills (name + description) "
        "in the current work directory."
    )
    params: type[Params] = Params

    def __init__(self, runtime: Runtime) -> None:
        super().__init__()
        self._runtime = runtime
        self._skills: dict[str, Skill] = runtime.skills
        # Lightweight runtimes used by embedders may only provide the startup
        # snapshot. Full CLI runtimes also provide a loader for dynamic discovery.
        self._skill_roots_loader: SkillRootsLoader | None = getattr(
            runtime, "skill_roots_loader", None
        )
        self._discovery_cache = SkillDiscoveryCache()

    async def _refresh_skills(self) -> None:
        if self._skill_roots_loader is None:
            return
        prev_names = set(self._skills.keys())
        roots = await self._skill_roots_loader()
        skills = await self._discovery_cache.discover(roots)
        new_index = index_skills(skills)
        # Preserve the dictionary identity: subagent runtimes share this index.
        self._skills.clear()
        self._skills.update(new_index)
        new_names = set(self._skills.keys())
        if new_names != prev_names:
            on_change = getattr(self._runtime, "on_skills_changed", None)
            if callable(on_change):
                added = sorted(new_names - prev_names)
                removed = sorted(prev_names - new_names)
                parts: list[str] = []
                if added:
                    parts.append(f"added: {', '.join(added)}")
                if removed:
                    parts.append(f"removed: {', '.join(removed)}")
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

    async def __call__(self, params: Params) -> ToolReturnValue:
        await self._refresh_skills()
        if not params.name.strip():
            usage_store = getattr(self._runtime, "skill_usage_store", None)
            usage_scores = usage_store.scores() if usage_store is not None else None
            llm = getattr(self._runtime, "llm", None)
            max_ctx = getattr(llm, "max_context_size", None) if llm is not None else None
            return ToolOk(
                output=format_skills_for_prompt(
                    self._skills.values(),
                    max_context_size=max_ctx,
                    usage_scores=usage_scores,
                ),
                brief="Listed available skills",
            )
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
        self._record_skill_usage(skill.name)
        return ToolOk(
            output=f"Skill file path: {path}\n\n{content}",
            brief=f"Loaded skill: {skill.name} ({path})",
        )
