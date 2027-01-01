"""Deterministic 5-step tool-name repair (V2).

Pure functions only: resolution never executes tools, never mutates caller
inputs, and never leaks schemas (suggestions carry tool names only). Whether a
resolved name is actually callable (first class / activated second class) is
enforced afterwards by ``KimiToolset``'s normal gates.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from rapidfuzz.distance import DamerauLevenshtein, Levenshtein

__all__ = [
    "NameResolutionV2",
    "ToolNameResolution",
    "norm_lookup_key",
    "build_curated_alias_map",
    "resolve_tool_name_v2",
]


@dataclass(frozen=True)
class NameResolutionV2:
    name: str | None
    corrected: bool
    reason: str  # "exact" | "mcp" | "norm" | "alias" | "dist1" | "none"
    suggestions: list[str]
    note: str | None
    available_first_class: list[str] = field(default_factory=list)


# Backward/alias spelling used in design notes.
ToolNameResolution = NameResolutionV2


def norm_lookup_key(s: str, *, strip_exe: bool = False) -> str:
    t = (s or "").strip().lower()
    if strip_exe and t.endswith(".exe"):
        t = t[:-4]
    return t.replace("-", "").replace("_", "").replace(" ", "")


# Base curated table (keys are already in norm_lookup_key form; entries only
# take effect when their target is loaded).
_BASE_ALIASES: dict[str, str] = {
    "shell": "pwsh",
    "terminal": "pwsh",
    "console": "pwsh",
    "bash": "pwsh",
    "sh": "pwsh",
    "zsh": "pwsh",
    "bashcommand": "pwsh",
    "powershell": "pwsh",
    "ps": "pwsh",
    "cmd": "pwsh",
    "command": "pwsh",
    "runcommand": "pwsh",
    "runshell": "pwsh",
    "executecommand": "pwsh",
    "execcommand": "pwsh",
    "shellcommand": "pwsh",
    "executeshell": "pwsh",
    "runpowershell": "pwsh",
    "readfile": "read",
    "writefile": "write",
    "editfile": "edit",
    "searchfiles": "grep",
    "ripgrep": "grep",
}


def build_curated_alias_map(platform: str, loaded: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    posix_shell_keys = (
        "shell",
        "terminal",
        "console",
        "cmd",
        "command",
        "runcommand",
        "runshell",
        "executecommand",
        "execcommand",
        "shellcommand",
        "bashcommand",
    )
    for k, raw_tgt in _BASE_ALIASES.items():
        tgt = raw_tgt
        if k in ("bash", "sh", "zsh", "bashcommand"):
            # When bash is loaded, bash/sh family aliases point to bash; when bash
            # is disabled (not loaded), they point to the primary shell (pwsh).
            tgt = "bash" if "bash" in loaded else "pwsh"
            if platform != "win32" and "bash" not in loaded and "pwsh" not in loaded:
                continue
        elif platform != "win32":
            # POSIX: generic shell aliases point to bash; PowerShell-specific names
            # only map to pwsh when pwsh is loaded, never forced onto bash.
            if k in posix_shell_keys:
                if "bash" in loaded:
                    tgt = "bash"
                else:
                    continue
            elif k in ("powershell", "ps", "runpowershell"):
                if "pwsh" in loaded:
                    tgt = "pwsh"
                else:
                    continue
        if tgt in loaded:
            out[k] = tgt
    return out


def _note_for(raw: str, canon: str) -> str:
    return f"Auto-corrected tool `{raw}` to `{canon}`. Call `{canon}` next time."


def resolve_tool_name_v2(
    raw_name: str,
    *,
    loaded_names: list[str],
    platform: str,
    first_class_names: set[str] | None = None,
    is_mcp_name: Callable[[str], bool] | None = None,
    resolve_mcp_alias: Callable[[str], str | None] | None = None,
    use_damerau: bool = True,
    extra_aliases: Mapping[str, str] | None = None,
) -> NameResolutionV2:
    loaded = set(loaded_names)
    fc = (
        first_class_names
        if first_class_names is not None
        else {n for n in loaded_names if not n.startswith("mcp__")}
    )
    mcp_pred = is_mcp_name if is_mcp_name is not None else (lambda n: n.startswith("mcp__"))
    dist = DamerauLevenshtein.distance if use_damerau else Levenshtein.distance

    # 0. Exact name (highest priority; never redirect an existing exact tool name).
    if raw_name in loaded:
        return NameResolutionV2(raw_name, False, "exact", [], None)

    # 1. Unique bare MCP alias (only when it resolves to a loaded tool).
    mcp_hit = resolve_mcp_alias(raw_name) if resolve_mcp_alias is not None else None
    if mcp_hit is not None and mcp_hit in loaded:
        return NameResolutionV2(mcp_hit, True, "mcp", [], _note_for(raw_name, mcp_hit))

    norm_variants: list[str] = []
    for nv in (norm_lookup_key(raw_name, strip_exe=False), norm_lookup_key(raw_name, strip_exe=True)):
        if nv and nv not in norm_variants:
            norm_variants.append(nv)

    # 2. Normalized match on registered canonical names (before platform aliases).
    canon_hits: list[str] = []
    for n in loaded_names:
        n_norms = {norm_lookup_key(n, strip_exe=False), norm_lookup_key(n, strip_exe=True)}
        if n_norms.intersection(norm_variants) and n not in canon_hits:
            canon_hits.append(n)
    if len(canon_hits) == 1:
        tgt = canon_hits[0]
        return NameResolutionV2(tgt, True, "norm", [], _note_for(raw_name, tgt))

    # 3. Platform-aware curated semantic aliases (all exact norm alias keys, including short keys).
    cond = build_curated_alias_map(platform, loaded)
    alias_hits: list[str] = []
    for nv in norm_variants:
        tgt = cond.get(nv)
        if tgt is not None and tgt in loaded and tgt not in alias_hits:
            alias_hits.append(tgt)
    if len(alias_hits) == 1:
        tgt = alias_hits[0]
        return NameResolutionV2(tgt, True, "alias", [], _note_for(raw_name, tgt))

    # 3b. Non-curated legacy redirects (e.g. Py -> python) may supply additional
    # exact aliases, but never override Step 2 canonical norm matches, curated
    # platform decisions on _BASE_ALIASES keys, or canonical `pwsh` itself.
    if extra_aliases:
        extra: dict[str, str] = {}
        for k, tgt in extra_aliases.items():
            nk = norm_lookup_key(k, strip_exe=False)
            if nk and nk not in _BASE_ALIASES and nk != "pwsh":
                extra[nk] = tgt
        extra_hits: list[str] = []
        for nv in norm_variants:
            tgt = extra.get(nv)
            if tgt is not None and tgt in loaded and tgt not in extra_hits:
                extra_hits.append(tgt)
        if len(extra_hits) == 1:
            tgt = extra_hits[0]
            return NameResolutionV2(tgt, True, "alias", [], _note_for(raw_name, tgt))

    # Precompute each non-MCP target's full lookup-key set (canonical norm keys +
    # all curated alias spellings) shared by steps 4 and 5.
    target_keys: dict[str, set[str]] = {}
    for n in loaded_names:
        if mcp_pred(n):
            # mcp__* never enters distance-1 auto-execution (suggestions only).
            continue
        ks = target_keys.setdefault(n, set())
        ks.add(norm_lookup_key(n, strip_exe=False))
        ks.add(norm_lookup_key(n, strip_exe=True))
    for k, tgt in cond.items():
        if tgt in target_keys:
            target_keys[tgt].add(k)
            target_keys[tgt].add(norm_lookup_key(k, strip_exe=True))
    target_keys = {t: {k for k in ks if k} for t, ks in target_keys.items() if any(ks)}
    target_keys = {t: ks for t, ks in target_keys.items() if ks}

    # 4. Bounded fuzzy match: d0 == 1 and second-best target distance d1 > d0.
    q = norm_variants[0] if norm_variants else ""
    if len(q) >= 3 and target_keys:
        t_dists = {
            t: min(dist(nv, k) for nv in norm_variants for k in ks)
            for t, ks in target_keys.items()
        }
        ranked = sorted((d, t) for t, d in t_dists.items())
        d0 = ranked[0][0]
        d1 = ranked[1][0] if len(ranked) > 1 else 999
        if d0 == 1 and d1 > d0:
            tgt = ranked[0][1]
            return NameResolutionV2(tgt, True, "dist1", [], _note_for(raw_name, tgt))

    # 5. Never execute: suggestions contain only genuinely close spelling
    # candidates (limit 1 for short queries, 2 for longer ones, max 3, names only).
    fc_list = sorted(n for n in loaded_names if n in fc and not mcp_pred(n))
    sugg: list[str] = []
    if target_keys and q:
        limit = 1 if len(q) <= 4 else 2
        t_best = {t: min(dist(q, k) for k in ks) for t, ks in target_keys.items()}
        ordered = sorted(
            ((d, t) for t, d in t_best.items() if d <= limit),
            key=lambda dt: (dt[0], 0 if dt[1] in fc else 1, dt[1]),
        )
        sugg = [t for _, t in ordered[:3]]
    return NameResolutionV2(None, False, "none", sugg, None, fc_list)
