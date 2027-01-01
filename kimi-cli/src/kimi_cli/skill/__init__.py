"""Skill specification discovery and loading utilities."""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from stat import S_ISDIR
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from kaos import get_current_kaos
from kaos.local import local_kaos
from kaos.path import KaosPath
from kimi_cli import logger
from kimi_cli.utils.frontmatter import parse_frontmatter

SkillType = Literal["standard"]

SkillScope = Literal["builtin", "user", "project", "extra"]
"""Where a skill was discovered from.

- ``builtin``: bundled with kimi-cli
- ``user``: from the user's home (``~/.kimi/skills``, ``~/.agents/skills``, ...)
- ``project``: from the current project's working directory
  (``<work_dir>/.kimi/skills``, ``<work_dir>/.agents/skills``, ...)
- ``extra``: from ``extra_skill_dirs`` config or ``--skills-dir`` override
"""


@dataclass(frozen=True, slots=True)
class ScopedSkillsRoot:
    """A skills directory paired with the scope it belongs to."""

    root: KaosPath
    scope: SkillScope


type SkillRootsLoader = Callable[[], Awaitable[list[ScopedSkillsRoot]]]
"""Resolve the current roots, including directories created after startup."""


def get_builtin_skills_dir() -> Path:
    """
    Get the built-in skills directory path.
    """
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        # Running in a PyInstaller bundle; use _MEIPASS to locate bundled resources
        # reliably on all platforms (avoids __file__ path issues in frozen envs on Windows)
        meipass = cast(str, sys._MEIPASS)  # pyright: ignore[reportAttributeAccessIssue,reportUnknownMemberType]
        return Path(meipass) / "kimi_cli" / "skills"
    return Path(__file__).parent.parent / "skills"


def _get_user_generic_skills_dir_candidates() -> tuple[KaosPath, ...]:
    """
    Get user-level generic skills directory candidates in priority order.

    Generic group: ``~/.config/agents/skills`` > ``~/.agents/skills``
    """
    return (
        KaosPath.home() / ".config" / "agents" / "skills",
        KaosPath.home() / ".agents" / "skills",
    )


def _get_user_brand_skills_dir_candidates() -> tuple[KaosPath, ...]:
    """
    Get user-level brand skills directory candidates in priority order.

    Brand group: ``~/.kimi/skills`` > ``~/.claude/skills`` > ``~/.codex/skills``
    """
    return (
        KaosPath.home() / ".kimi" / "skills",
        KaosPath.home() / ".claude" / "skills",
        KaosPath.home() / ".codex" / "skills",
    )


def _get_project_generic_skills_dir_candidates(work_dir: KaosPath) -> tuple[KaosPath, ...]:
    """
    Get project-level generic skills directory candidates.

    Generic group: ``.agents/skills``
    """
    return (work_dir / ".agents" / "skills",)


def _get_project_brand_skills_dir_candidates(work_dir: KaosPath) -> tuple[KaosPath, ...]:
    """
    Get project-level brand skills directory candidates in priority order.

    Brand group: ``.kimi/skills`` > ``.claude/skills`` > ``.codex/skills``
    """
    return (
        work_dir / ".kimi" / "skills",
        work_dir / ".claude" / "skills",
        work_dir / ".codex" / "skills",
    )


def _supports_builtin_skills() -> bool:
    """Return True when the active KAOS backend can read bundled skills."""
    current_name = get_current_kaos().name
    return current_name in (local_kaos.name, "acp")


async def find_first_existing_dir(candidates: Iterable[KaosPath]) -> KaosPath | None:
    """
    Return the first existing directory from candidates.
    """
    for candidate in candidates:
        if await candidate.is_dir():
            return candidate
    return None


async def find_user_skills_dirs(
    *,
    merge_brands: bool = False,
) -> list[KaosPath]:
    """
    Return user-level skills directories from both brand and generic groups.

    The brand group comes first because brand-specific directories have
    higher specificity.  When *merge_brands* is ``False`` (default), only the
    first existing brand directory is used.  When ``True``, all existing brand
    directories are included (priority order: kimi > claude > codex).
    """
    dirs: list[KaosPath] = []
    if merge_brands:
        for candidate in _get_user_brand_skills_dir_candidates():
            if await candidate.is_dir():
                dirs.append(candidate)
    else:
        if brand := await find_first_existing_dir(
            _get_user_brand_skills_dir_candidates(),
        ):
            dirs.append(brand)
    if generic := await find_first_existing_dir(
        _get_user_generic_skills_dir_candidates(),
    ):
        dirs.append(generic)
    return dirs


async def find_project_skills_dirs(
    work_dir: KaosPath,
    *,
    merge_brands: bool = False,
) -> list[KaosPath]:
    """
    Return project-level skills directories from both brand and generic groups.

    Discovery starts at the **project root** (the nearest ``.git`` ancestor
    of ``work_dir``), so launching kimi-cli from a subdirectory — for example
    a monorepo package — still surfaces skills defined at the repository root.
    Falls back to ``work_dir`` itself when no ``.git`` marker is found, to
    avoid accidentally walking up into unrelated parent trees.

    The brand group comes first because brand-specific directories have
    higher specificity.  When *merge_brands* is ``False`` (default), only the
    first existing brand directory is used.  When ``True``, all existing brand
    directories are included (priority order: kimi > claude > codex).
    """
    from kimi_cli.utils.path import find_project_root

    work_dir = await find_project_root(work_dir)
    dirs: list[KaosPath] = []
    brand_candidates = _get_project_brand_skills_dir_candidates(work_dir)
    if merge_brands:
        for candidate in brand_candidates:
            if await candidate.is_dir():
                dirs.append(candidate)
    else:
        if brand := await find_first_existing_dir(brand_candidates):
            dirs.append(brand)
    generic_candidates = _get_project_generic_skills_dir_candidates(work_dir)
    if generic := await find_first_existing_dir(generic_candidates):
        dirs.append(generic)
    return dirs


async def resolve_skills_roots(
    work_dir: KaosPath,
    *,
    skills_dirs: Sequence[KaosPath] | None = None,
    merge_brands: bool = False,
    extra_skill_dirs: Sequence[str] | None = None,
) -> list[ScopedSkillsRoot]:
    """Resolve layered skill roots with their scope labels.

    Scope labels let the system-prompt renderer group skills so the model can
    tell a user-scope skill from a project-scope one. Roots are ordered
    **highest priority first** — ``discover_skills_from_roots`` keeps the first
    match per skill name, so this ordering controls which scope "wins" when the
    same skill name exists in several places:

        Project > User > Extra(config) > Extra(plugins) > Built-in

    ``extra_skill_dirs`` is **additive** (not an override) and scoped as
    ``extra``; each entry may be:

    - An absolute path (used as-is)
    - ``~/...`` (expanded against ``$HOME``)
    - A relative path (resolved against the **project root** — the nearest
      ``.git`` directory above ``work_dir``, or ``work_dir`` itself if none)

    Non-existent entries are silently dropped. Duplicates collapse to one.
    """
    from kimi_cli.plugin.manager import get_plugins_dir
    from kimi_cli.utils.path import find_project_root

    scoped: list[ScopedSkillsRoot] = []
    seen: set[str] = set()

    def _append(root: KaosPath, scope: SkillScope) -> None:
        # Dedupe so symlinks, ``..`` segments, and trailing slashes don't
        # produce phantom duplicate entries in the system prompt. Note that
        # ``KaosPath.canonical()`` only normalizes path segments; it does NOT
        # resolve symlinks. So on local backends we walk symlinks via
        # ``pathlib.Path.resolve()`` first, then fall through to
        # ``canonical()`` for ``..`` / trailing-slash normalization. Non-local
        # backends keep the canonical-only path because ``Path.resolve()``
        # would walk the wrong filesystem.
        resolved = root
        if get_current_kaos().name == local_kaos.name:
            try:
                local_resolved = Path(str(root)).resolve()
            except OSError:
                # Keep the original path; canonical() below still does what it can.
                pass
            else:
                resolved = KaosPath.unsafe_from_local_path(local_resolved)
        try:
            canon = resolved.canonical()
        except OSError:
            canon = resolved
        key = str(canon)
        if key in seen:
            return
        seen.add(key)
        scoped.append(ScopedSkillsRoot(root=canon, scope=scope))

    if skills_dirs:
        # --skills-dir overrides user/project auto-discovery, but runs at the
        # top of priority order so its skills take precedence, matching the
        # "closer to the user's explicit intent, higher priority" principle.
        for d in skills_dirs:
            _append(d, "extra")
    else:
        for d in await find_project_skills_dirs(work_dir, merge_brands=merge_brands):
            _append(d, "project")
        for d in await find_user_skills_dirs(merge_brands=merge_brands):
            _append(d, "user")

    if extra_skill_dirs:
        project_root = await find_project_root(work_dir)
        for raw in extra_skill_dirs:
            resolved = _resolve_extra_skill_dir(raw, project_root)
            if resolved is None:
                continue
            try:
                is_dir = await resolved.is_dir()
            except OSError as exc:
                logger.info(
                    "Skipping extra_skill_dirs entry {path}: {error}",
                    path=resolved,
                    error=exc,
                )
                continue
            if not is_dir:
                continue
            _append(resolved, "extra")

    # Plugins are always discoverable; treat as "extra" origin for prompt
    # grouping but place them below config-declared extras (user intent wins).
    plugins_path = get_plugins_dir()
    try:
        plugins_is_dir = plugins_path.is_dir()
    except OSError:
        plugins_is_dir = False
    if plugins_is_dir:
        _append(KaosPath.unsafe_from_local_path(plugins_path), "extra")

    if _supports_builtin_skills():
        _append(
            KaosPath.unsafe_from_local_path(get_builtin_skills_dir()),
            "builtin",
        )
    return scoped


def _resolve_extra_skill_dir(raw: str, project_root: KaosPath) -> KaosPath | None:
    """Resolve a single ``extra_skill_dirs`` entry to a KaosPath, or None on error.

    Expands ``~``; treats non-absolute entries as relative to *project_root*.
    """
    if not raw:
        return None
    try:
        p = Path(raw).expanduser()
    except (RuntimeError, OSError):
        # ``expanduser`` can raise on malformed HOME or platform-specific
        # oddities; treat any failure as a dropped entry rather than let it
        # kill skill discovery.
        return None
    if p.is_absolute():
        return KaosPath.unsafe_from_local_path(p)
    return KaosPath.unsafe_from_local_path(Path(str(project_root)) / p)


def normalize_skill_name(name: str) -> str:
    """Normalize a skill name for lookup."""
    return name.casefold()


def index_skills(skills: Iterable[Skill]) -> dict[str, Skill]:
    """Build a lookup table for skills by normalized name."""
    return {normalize_skill_name(skill.name): skill for skill in skills}


async def discover_skills_from_roots(
    scoped_roots: Iterable[ScopedSkillsRoot],
) -> list[Skill]:
    """Discover skills from scope-labelled roots.

    When the same skill name appears in multiple roots, the **first occurrence
    wins** (higher priority roots come first in :func:`resolve_skills_roots`'s
    output). Each returned :class:`Skill` carries the scope of the root it came
    from.
    """
    skills_by_name: dict[str, Skill] = {}
    for scoped in scoped_roots:
        for skill in await discover_skills(scoped.root, scope=scoped.scope):
            skills_by_name.setdefault(normalize_skill_name(skill.name), skill)
    return sorted(skills_by_name.values(), key=lambda s: s.name)


_SCOPE_HEADINGS: tuple[tuple[SkillScope, str], ...] = (
    ("project", "Project"),
    ("user", "User"),
    ("extra", "Extra"),
    ("builtin", "Built-in"),
)
"""Scope headings for the system-prompt skills block, in the order they appear.

Project first (most specific), then User, Extra, and finally Built-in (least
specific). Matches the priority the model should give when multiple scopes
define a skill with the same name.
"""


_SKILL_TOOL_HINT = "Use the `skill` tool with a skill name to read its full SKILL.md document."
_SKILL_READ_HINT = (
    "The `skill` tool is currently deferred (locked); read a skill's SKILL.md file "
    "directly with the `read` tool using the Path listed for that skill."
)
DEFAULT_SKILL_CATALOG_MAX_TOKENS = 1_200
DEFAULT_SKILL_CATALOG_RATIO = 0.02
DEFAULT_SKILL_DESCRIPTION_MAX_CHARS = 120


def compute_skill_catalog_budget(
    max_context_size: int | None = None,
    *,
    ratio: float = DEFAULT_SKILL_CATALOG_RATIO,
    hard_cap: int = DEFAULT_SKILL_CATALOG_MAX_TOKENS,
) -> int:
    """Compute skill catalog prompt token budget: ``min(2% window, 1_200)``."""
    if max_context_size is None or max_context_size <= 0:
        return hard_cap
    return max(128, min(int(max_context_size * ratio), hard_cap))


def _cap_skill_description(description: str, max_chars: int) -> str:
    if max_chars <= 0 or len(description) <= max_chars:
        return description
    return description[: max(1, max_chars - 1)].rstrip() + "…"


def format_skills_for_prompt(
    skills: Iterable[Skill],
    *,
    max_context_size: int | None = None,
    max_budget_tokens: int | None = None,
    max_description_chars: int = DEFAULT_SKILL_DESCRIPTION_MAX_CHARS,
    usage_scores: Mapping[str, float] | None = None,
    skill_tool_deferred: bool = False,
) -> str:
    """Render *skills* grouped by scope for injection into the system prompt.

    Enforces prompt-budget discipline:
    - Each skill's description is capped at *max_description_chars* (default 120).
    - Total catalog tokens are bounded by *max_budget_tokens* or
      ``min(2% * max_context_size, 1_200)``.
    - Within each scope, higher decayed *usage_scores* rank ahead of unused
      skills (alphabetical tie-breaker).
    - Overflow skills degrade gracefully to name-only entries so every skill
      remains discoverable via the ``skill`` tool without blowing the budget.
    """
    from kimi_cli.utils.tokens import count_tokens

    skill_list = list(skills)
    if not skill_list:
        return "No skills found."

    budget = (
        max(64, max_budget_tokens)
        if max_budget_tokens is not None
        else compute_skill_catalog_budget(max_context_size)
    )

    def _usage(skill: Skill) -> float:
        if not usage_scores:
            return 0.0
        return float(usage_scores.get(normalize_skill_name(skill.name), 0.0))

    grouped: dict[SkillScope, list[Skill]] = {s: [] for s, _ in _SCOPE_HEADINGS}
    for skill in skill_list:
        grouped.setdefault(skill.scope, []).append(skill)

    # Sort each bucket: highest decayed usage first, alphabetical tie-breaker.
    for bucket in grouped.values():
        bucket.sort(key=lambda s: (-_usage(s), s.name))

    def _render(full_names: set[str], name_only_names: set[str], omitted_count: int = 0) -> str:
        sections: list[str] = []
        for scope, heading in _SCOPE_HEADINGS:
            bucket = grouped.get(scope) or []
            if not bucket:
                continue
            lines = [f"### {heading}"]
            emitted_any = False
            overflow_names: list[str] = []
            for skill in bucket:
                norm_name = normalize_skill_name(skill.name)
                if norm_name in full_names:
                    emitted_any = True
                    lines.append(f"- {skill.name}")
                    desc = _cap_skill_description(skill.description, max_description_chars)
                    lines.append(f"  - Description: {desc}")
                    if skill_tool_deferred:
                        lines.append(f"  - Path: {skill.skill_md_file}")
                elif norm_name in name_only_names:
                    emitted_any = True
                    if skill_tool_deferred:
                        lines.append(f"- {skill.name} (Path: {skill.skill_md_file})")
                    else:
                        overflow_names.append(skill.name)
            if overflow_names:
                lines.append(f"- Additional (name-only): {', '.join(overflow_names)}")
            if emitted_any:
                sections.append("\n".join(lines))
        if not sections and omitted_count > 0:
            if skill_tool_deferred:
                sections.append(f"({omitted_count} skill(s) available)")
            else:
                sections.append(f"({omitted_count} skill(s) available; call `skill(name=\"\")` to browse)")
        elif omitted_count > 0:
            sections.append(f"(+{omitted_count} more skill(s) omitted due to budget)")
        if not sections:
            return "No skills found."
        hint = _SKILL_READ_HINT if skill_tool_deferred else _SKILL_TOOL_HINT
        return "\n\n".join(sections) + "\n\n" + hint

    # Fast path: try rendering all skills with capped descriptions first.
    all_names = {normalize_skill_name(s.name) for s in skill_list}
    full_render = _render(all_names, set())
    if count_tokens(full_render) <= budget:
        return full_render

    # Budget exceeded: prioritize by (scope order, -usage, name).
    scope_rank = {scope: idx for idx, (scope, _) in enumerate(_SCOPE_HEADINGS)}
    prioritized = sorted(
        skill_list,
        key=lambda s: (scope_rank.get(s.scope, 99), -_usage(s), s.name),
    )

    # Start with all skills as name-only, then promote highest-priority skills
    # to full description while strictly within *budget*.
    full_set: set[str] = set()
    name_only_set: set[str] = {normalize_skill_name(s.name) for s in prioritized}

    # First ensure even the all-name-only baseline fits inside budget; drop
    # lowest-priority names into an omitted count if hundreds of skills exist.
    omitted = 0
    if count_tokens(_render(full_set, name_only_set, omitted)) > budget:
        for skill in reversed(prioritized):
            norm_name = normalize_skill_name(skill.name)
            if norm_name in name_only_set:
                name_only_set.remove(norm_name)
                omitted += 1
                if count_tokens(_render(full_set, name_only_set, omitted)) <= budget:
                    break

    for skill in prioritized:
        norm_name = normalize_skill_name(skill.name)
        if norm_name not in name_only_set:
            continue
        full_set.add(norm_name)
        name_only_set.remove(norm_name)
        candidate = _render(full_set, name_only_set, omitted)
        if count_tokens(candidate) > budget:
            full_set.remove(norm_name)
            name_only_set.add(norm_name)

    return _render(full_set, name_only_set, omitted)


class Skill(BaseModel):
    """Information about a single skill."""

    model_config = ConfigDict(extra="ignore", arbitrary_types_allowed=True)

    name: str
    description: str
    type: SkillType = "standard"
    dir: KaosPath
    """The skill's resource directory. For subdirectory-form skills this is the
    per-skill directory; for flat ``.md`` skills it is the parent skills root."""
    skill_md_file: KaosPath
    """Path to the markdown file that holds the skill body. For subdirectory
    skills this is ``dir/SKILL.md``; for flat skills this is the ``.md`` file
    itself."""
    scope: SkillScope = Field(...)
    """Which scope this skill was discovered from. Required; discovery always
    stamps it. The system-prompt renderer groups skills by this label so the
    model can tell user-scope from project-scope skills."""


async def discover_skills(
    skills_dir: KaosPath,
    *,
    scope: SkillScope,
) -> list[Skill]:
    """Discover all skills in the given directory.

    Two layouts are supported side by side:

    1. **Subdirectory**: ``<skills_dir>/<name>/SKILL.md`` — the canonical layout.
    2. **Flat**: ``<skills_dir>/<name>.md`` — a single-file skill. Handy for
       users migrating from agent tooling that stores skills as flat markdown
       files.

    When both forms share the same normalized name in one directory, the
    subdirectory form wins and a warning is emitted.

    *scope* is stamped onto each discovered :class:`Skill` so the system-prompt
    renderer can group skills by where they came from (user / project / extra /
    builtin).
    """
    try:
        is_dir = await skills_dir.is_dir()
    except OSError as exc:
        logger.warning(
            "Cannot stat skills directory {path}, skipping: {error}",
            path=skills_dir,
            error=exc,
        )
        return []
    if not is_dir:
        return []

    skills_by_name: dict[str, Skill] = {}

    # Pass 1: subdirectory form (canonical).
    try:
        async for entry in skills_dir.iterdir():
            try:
                if not await entry.is_dir():
                    continue
                skill_md = entry / "SKILL.md"
                if not await skill_md.is_file():
                    continue
                content = await skill_md.read_text(encoding="utf-8")
            except OSError as exc:
                logger.info(
                    "Skipping unreadable skill entry {path}: {error}",
                    path=entry,
                    error=exc,
                )
                continue
            try:
                skill = parse_skill_text(
                    content, dir_path=entry, skill_md_file=skill_md, scope=scope
                )
            except Exception as exc:
                logger.info("Skipping invalid skill at {}: {}", skill_md, exc)
                continue
            skills_by_name[normalize_skill_name(skill.name)] = skill
    except OSError as exc:
        logger.warning(
            "Failed to iterate skills directory {path}: {error}",
            path=skills_dir,
            error=exc,
        )
        return sorted(skills_by_name.values(), key=lambda s: s.name)

    # Pass 2: flat ``.md`` form, skipping names already claimed by a subdir.
    try:
        async for entry in skills_dir.iterdir():
            try:
                if await entry.is_dir():
                    continue
            except OSError as exc:
                logger.info(
                    "Skipping unstattable entry {path}: {error}",
                    path=entry,
                    error=exc,
                )
                continue
            if not entry.name.lower().endswith(".md"):
                continue
            # A bare ``SKILL.md`` at the top of skills_dir is a stray marker file,
            # not a skill — it has no per-skill directory to associate with.
            if entry.name.upper() == "SKILL.MD":
                continue

            try:
                content = await entry.read_text(encoding="utf-8")
                skill = parse_skill_text(
                    content,
                    dir_path=skills_dir,
                    skill_md_file=entry,
                    scope=scope,
                    flat_file=entry,
                )
            except Exception as exc:
                logger.info("Skipping invalid flat skill at {}: {}", entry, exc)
                continue

            key = normalize_skill_name(skill.name)
            if key in skills_by_name:
                logger.warning(
                    "Flat skill {flat} shadowed by subdirectory skill of the same "
                    "name at {sub}; the subdirectory version is used.",
                    flat=entry,
                    sub=skills_by_name[key].dir,
                )
                continue
            skills_by_name[key] = skill
    except OSError as exc:
        logger.warning(
            "Failed to iterate skills directory for flat scan {path}: {error}",
            path=skills_dir,
            error=exc,
        )

    return sorted(skills_by_name.values(), key=lambda s: s.name)


type _PathMarker = tuple[int, int, int, int, float, float]
"""Metadata used to detect changes without rereading a skill document."""


type _PathMarkers = dict[str, _PathMarker | None]


@dataclass(frozen=True, slots=True)
class _SkillRootCacheEntry:
    skills: list[Skill]
    markers: _PathMarkers


async def _path_marker(path: KaosPath) -> _PathMarker:
    """Return metadata that changes when a file or directory is modified."""
    stat = await path.stat()
    return (
        stat.st_mode,
        stat.st_ino,
        stat.st_dev,
        stat.st_size,
        stat.st_mtime,
        stat.st_ctime,
    )


async def _skill_tree_markers(skills_dir: KaosPath) -> _PathMarkers | None:
    """Snapshot metadata for the two directory levels used by skill discovery.

    Root entries detect added, removed, and flat-file skills. Per-skill directory
    markers detect a new SKILL.md in an existing directory, while SKILL.md file
    markers detect in-place edits. No file contents are read here.
    """
    markers: _PathMarkers = {}
    try:
        markers[str(skills_dir)] = await _path_marker(skills_dir)
        async for entry in skills_dir.iterdir():
            marker = await _path_marker(entry)
            markers[str(entry)] = marker
            if not S_ISDIR(marker[0]):
                continue
            skill_md = entry / "SKILL.md"
            try:
                markers[str(skill_md)] = await _path_marker(skill_md)
            except OSError:
                # Keep missing files in the snapshot. Comparing path keys and
                # None markers detects creation even on filesystems whose
                # directory timestamps are too coarse to change immediately.
                markers[str(skill_md)] = None
    except OSError:
        # Do not cache a partial snapshot. The next call must retry discovery.
        return None
    return markers


class SkillDiscoveryCache:
    """Cache discovered skills until their file or directory metadata changes.

    Each call compares the direct directory listing and file metadata instead
    of rereading and parsing every skill. Comparing path keys as well as marker
    values also handles filesystems with coarse directory timestamps. A dirty
    root is rediscovered independently, so a change in one skills directory
    does not invalidate the other roots.
    """

    def __init__(self) -> None:
        self._entries: dict[tuple[str, SkillScope], _SkillRootCacheEntry] = {}
        self._lock = asyncio.Lock()

    async def discover(
        self,
        scoped_roots: Iterable[ScopedSkillsRoot],
    ) -> list[Skill]:
        """Return current skills, rescanning only roots whose markers changed."""
        async with self._lock:
            roots = list(scoped_roots)
            active_keys = {(str(scoped.root), scoped.scope) for scoped in roots}
            self._entries = {
                key: entry for key, entry in self._entries.items() if key in active_keys
            }

            skills_by_name: dict[str, Skill] = {}
            for scoped in roots:
                for skill in await self._discover_root(scoped):
                    skills_by_name.setdefault(normalize_skill_name(skill.name), skill)
            return sorted(skills_by_name.values(), key=lambda s: s.name)

    async def _discover_root(self, scoped: ScopedSkillsRoot) -> list[Skill]:
        key = (str(scoped.root), scoped.scope)
        cached = self._entries.get(key)
        if cached is not None:
            current_markers = await _skill_tree_markers(scoped.root)
            if current_markers is not None and current_markers == cached.markers:
                return cached.skills

        skills = await discover_skills(scoped.root, scope=scoped.scope)
        markers = await _skill_tree_markers(scoped.root)
        if markers is None:
            self._entries.pop(key, None)
        else:
            self._entries[key] = _SkillRootCacheEntry(skills=skills, markers=markers)
        return skills


_DESCRIPTION_FALLBACK_MAX_LEN = 240
"""Max length for the body-derived description fallback. Longer first lines are
truncated with an ellipsis. The spec caps ``description`` at 1024 chars, but
for a fallback used when the user forgot to set one, a tighter cap keeps the
system prompt compact.
"""


def parse_skill_text(
    content: str,
    *,
    dir_path: KaosPath,
    skill_md_file: KaosPath,
    scope: SkillScope,
    flat_file: KaosPath | None = None,
) -> Skill:
    """Parse skill markdown content to extract name and description.

    *flat_file* is passed only to compute the default ``name`` from the filename
    stem when there is no frontmatter ``name``. *skill_md_file* points at the
    actual markdown file (``dir_path/SKILL.md`` for subdir skills, the ``.md``
    itself for flat ones) and is stamped onto the returned :class:`Skill`.

    The ``description`` resolution applies the same three-step chain regardless
    of form: frontmatter ``description`` → first non-empty body line →
    ``"No description provided."``.
    """
    frontmatter = parse_frontmatter(content) or {}
    default_name = _strip_md_suffix(flat_file.name) if flat_file is not None else dir_path.name
    name = frontmatter.get("name") or default_name

    description = frontmatter.get("description")
    if not description:
        body_fallback = _first_meaningful_line(content)
        description = _truncate(body_fallback) if body_fallback else "No description provided."

    skill_type = frontmatter.get("type") or "standard"
    if skill_type not in ("standard", "flow"):
        raise ValueError(f'Invalid skill type "{skill_type}"')
    if skill_type == "flow":
        # Flow skills are no longer supported; degrade gracefully to a
        # standard skill so the markdown body remains usable as a prompt.
        logger.warning(
            "Skill {name} declares type 'flow', which is no longer supported; "
            "loading it as a standard skill.",
            name=name,
        )
        skill_type = "standard"

    return Skill(
        name=name,
        description=description,
        type=skill_type,
        dir=dir_path,
        skill_md_file=skill_md_file,
        scope=scope,
    )


def _strip_md_suffix(filename: str) -> str:
    """Return *filename* without a trailing ``.md`` (case-insensitive)."""
    if filename.lower().endswith(".md"):
        return filename[: -len(".md")]
    return filename


def _truncate(text: str, limit: int = _DESCRIPTION_FALLBACK_MAX_LEN) -> str:
    """Clip *text* to *limit* chars, appending an ellipsis if truncated."""
    text = text.strip()
    if len(text) <= limit:
        return text
    # Reserve one char for the ellipsis
    return text[: limit - 1].rstrip() + "…"


def _first_meaningful_line(content: str) -> str | None:
    """Return the first non-empty line of *content*'s body, or None.

    Uses :func:`strip_frontmatter` to drop any leading YAML block, so the
    frontmatter-skipping logic lives in one place (see
    :mod:`kimi_cli.utils.frontmatter`). A malformed frontmatter opener that
    never closes leaves ``strip_frontmatter`` a no-op; skip standalone
    ``---`` delimiter lines here so the stray opener does not silently
    become the fallback description.
    """
    from kimi_cli.utils.frontmatter import strip_frontmatter

    body = strip_frontmatter(content)
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped == "---":
            continue
        return stripped
    return None

