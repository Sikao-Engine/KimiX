"""Tests for V2 tool-name resolution (§15.5B) and second-class non-bypass."""

from __future__ import annotations

import asyncio
import random
from typing import Any, ClassVar

import orjson
import pytest
from pydantic import BaseModel
from rapidfuzz.distance import DamerauLevenshtein, Levenshtein

from kimi_cli.soul.tool_name_repair import (
    NameResolutionV2,
    ToolNameResolution,
    build_curated_alias_map,
    norm_lookup_key,
    resolve_tool_name_v2,
)
from kimi_cli.wire.types import ToolCall, ToolResult
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue

_BASE_LOADED = ["read", "write", "edit", "grep", "glob"]


def _loaded_for(platform_kind: str) -> list[str]:
    if platform_kind == "win32_pwsh_only":
        return ["pwsh", *_BASE_LOADED]
    if platform_kind == "win32_both":
        return ["bash", "pwsh", *_BASE_LOADED]
    if platform_kind == "posix_bash":
        return ["bash", *_BASE_LOADED]
    if platform_kind == "no_shell":
        return list(_BASE_LOADED)
    raise ValueError(platform_kind)


def _resolve(raw: str, kind: str, platform: str, **kwargs: Any) -> NameResolutionV2:
    return resolve_tool_name_v2(
        raw,
        loaded_names=_loaded_for(kind),
        platform=platform,
        **kwargs,
    )


def test_norm_lookup_key_and_exe_variants() -> None:
    assert norm_lookup_key("  Read_File  ") == "readfile"
    assert norm_lookup_key("Power-Shell") == "powershell"
    assert norm_lookup_key("pwsh.exe", strip_exe=True) == "pwsh"
    assert norm_lookup_key("pwsh.exe", strip_exe=False) == "pwsh.exe"
    assert norm_lookup_key("") == ""


def test_name_resolution_alias_export() -> None:
    assert ToolNameResolution is NameResolutionV2
    r = resolve_tool_name_v2("read", loaded_names=["read"], platform="linux")
    assert isinstance(r, ToolNameResolution)


def test_exact_never_redirected_when_both_loaded() -> None:
    r = _resolve("bash", "win32_both", "win32")
    assert (r.name, r.corrected, r.reason, r.note, r.suggestions) == (
        "bash",
        False,
        "exact",
        None,
        [],
    )


def test_canonical_norm_beats_platform_redirect() -> None:
    for raw in ("Bash", "BASH"):
        r = _resolve(raw, "win32_both", "win32")
        assert (r.name, r.reason, r.corrected) == ("bash", "norm", True)
        assert r.note is not None and "Auto-corrected" in r.note
    r_absent = _resolve("Bash", "win32_pwsh_only", "win32")
    assert (r_absent.name, r_absent.reason) == ("pwsh", "alias")


def test_mcp_alias_unique_only() -> None:
    loaded = ["mcp__srv__search", "read"]
    r = resolve_tool_name_v2(
        "search",
        loaded_names=loaded,
        platform="linux",
        resolve_mcp_alias=lambda name: "mcp__srv__search" if name == "search" else None,
    )
    assert (r.name, r.corrected, r.reason) == ("mcp__srv__search", True, "mcp")

    # Resolver pointing at an unloaded name is never adopted.
    r_missing = resolve_tool_name_v2(
        "search",
        loaded_names=loaded,
        platform="linux",
        resolve_mcp_alias=lambda name: "mcp__srv__not_loaded",
    )
    assert r_missing.name != "mcp__srv__not_loaded"
    assert r_missing.reason != "mcp"

    # Ambiguous resolver (None) falls through without guessing.
    r_ambig = resolve_tool_name_v2(
        "search",
        loaded_names=loaded,
        platform="linux",
        resolve_mcp_alias=lambda name: None,
    )
    assert r_ambig.reason != "mcp"


def test_extra_aliases_respect_norm_curated_and_loaded_boundaries() -> None:
    loaded = ["bash", "python", "read"]
    extra = {
        "py": "python",
        "powershell": "bash",  # must NOT override curated omission on POSIX
        "pwsh": "bash",  # canonical pwsh never redirected to bash when absent
        "appendfile": "read",
        "missing_alias": "not_loaded_tool",
    }
    r_py = resolve_tool_name_v2(
        "Py", loaded_names=loaded, platform="linux", extra_aliases=extra
    )
    assert (r_py.name, r_py.reason) == ("python", "alias")

    # Loaded canonical norm still beats extra_aliases.
    r_bash = resolve_tool_name_v2(
        "bash",
        loaded_names=["bash", "read"],
        platform="linux",
        extra_aliases={"bash": "read"},
    )
    assert (r_bash.name, r_bash.reason) == ("bash", "exact")

    r_ps = resolve_tool_name_v2(
        "powershell", loaded_names=loaded, platform="linux", extra_aliases=extra
    )
    assert r_ps.name is None

    r_pwsh = resolve_tool_name_v2(
        "pwsh", loaded_names=loaded, platform="linux", extra_aliases=extra
    )
    assert r_pwsh.name is None  # pwsh not loaded: never redirected to bash

    r_append = resolve_tool_name_v2(
        "AppendFile", loaded_names=loaded, platform="linux", extra_aliases=extra
    )
    assert r_append.name == "read"

    r_missing = resolve_tool_name_v2(
        "missing_alias", loaded_names=loaded, platform="linux", extra_aliases=extra
    )
    assert r_missing.name is None


def test_norm_collision_not_unique_falls_through() -> None:
    loaded = ["Foo-Bar", "foo_bar", "read"]
    r = resolve_tool_name_v2("foo-bar!", loaded_names=loaded, platform="linux")
    # "foo-bar" is not exact; norm collision is ambiguous and never picks blindly.
    r2 = resolve_tool_name_v2("FOO-BAR", loaded_names=loaded, platform="linux")
    assert r2.reason != "norm"
    assert r2.name is None
    assert r.name is None


@pytest.mark.parametrize(
    "platform,kind,expected",
    [
        # Windows pwsh-only (PR-E default Windows surface).
        (
            "win32",
            "win32_pwsh_only",
            {
                "shell": "pwsh",
                "terminal": "pwsh",
                "console": "pwsh",
                "bash": "pwsh",
                "sh": "pwsh",
                "cmd": "pwsh",
                "powershell": "pwsh",
                "ps": "pwsh",
                "run_command": "pwsh",
                "exec_command": "pwsh",
                "execute_command": "pwsh",
                "run_command": "pwsh",
                "read_file": "read",
                "write_file": "write",
                "edit_file": "edit",
                "search_files": "grep",
                "ripgrep": "grep",
                "powershell.exe": "pwsh",
                "cmd.exe": "pwsh",
            },
        ),
        # Windows with bash explicitly enabled alongside pwsh.
        (
            "win32",
            "win32_both",
            {
                "shell": "pwsh",
                "terminal": "pwsh",
                "bash": "bash",
                "sh": "bash",
                "cmd": "pwsh",
                "powershell": "pwsh",
                "read_file": "read",
                "write_file": "write",
                "edit_file": "edit",
            },
        ),
        # POSIX bash-only: generic shell names -> bash, PowerShell names never forced to bash.
        (
            "linux",
            "posix_bash",
            {
                "shell": "bash",
                "terminal": "bash",
                "sh": "bash",
                "cmd": "bash",
                "bash": "bash",
                "read_file": "read",
                "write_file": "write",
                "edit_file": "edit",
            },
        ),
        (
            "darwin",
            "posix_bash",
            {
                "shell": "bash",
                "terminal": "bash",
                "bash": "bash",
            },
        ),
    ],
)
def test_platform_curated_alias_matrix(
    platform: str, kind: str, expected: dict[str, str]
) -> None:
    for raw, target in expected.items():
        r = _resolve(raw, kind, platform)
        assert r.name == target, f"{platform}/{kind}/{raw}: got {r}"
        if raw == target:
            assert r.reason == "exact"
        else:
            assert r.corrected is True


@pytest.mark.parametrize("raw", ["powershell", "ps", "runpowershell"])
def test_posix_bash_only_never_maps_powershell_to_bash(raw: str) -> None:
    r = _resolve(raw, "posix_bash", "linux")
    assert r.name is None, f"{raw} must not auto-route to bash: {r}"


def test_no_shell_loaded_has_no_shell_alias() -> None:
    amap = build_curated_alias_map("linux", set(_BASE_LOADED))
    assert "shell" not in amap and "bash" not in amap and "pwsh" not in amap.values()
    r = _resolve("shell", "no_shell", "linux")
    assert r.name is None


@pytest.mark.parametrize(
    "raw,expected_name,expected_reason",
    [
        ("pwsh.exe", "pwsh", "norm"),
        ("powershell.exe", "pwsh", "alias"),
        ("cmd.exe", "pwsh", "alias"),
    ],
)
def test_exe_suffix_handling(raw: str, expected_name: str, expected_reason: str) -> None:
    r = _resolve(raw, "win32_pwsh_only", "win32")
    assert (r.name, r.reason) == (expected_name, expected_reason)


def test_exact_exe_custom_tool_wins_step0() -> None:
    r = resolve_tool_name_v2(
        "custom.exe",
        loaded_names=["custom.exe", "custom"],
        platform="win32",
    )
    assert (r.name, r.corrected, r.reason) == ("custom.exe", False, "exact")


def test_bounded_distance_d1_unique_vs_tie_rejection() -> None:
    # d=1 unique auto-corrects and carries a note.
    r = _resolve("shel", "win32_pwsh_only", "win32")
    assert (r.name, r.reason) == ("pwsh", "dist1")
    assert r.note is not None

    gred_dl = _resolve("gred", "posix_bash", "linux", use_damerau=True)
    gred_lev = _resolve("gred", "posix_bash", "linux", use_damerau=False)
    assert (gred_dl.name, gred_dl.reason) == ("grep", "dist1")
    assert (gred_lev.name, gred_lev.reason) == ("grep", "dist1")

    assert (_resolve("raed", "win32_pwsh_only", "win32", use_damerau=True).name, "dist1") == (
        "read",
        "dist1",
    )
    raed_lev = _resolve("raed", "win32_pwsh_only", "win32", use_damerau=False)
    assert raed_lev.name is None and raed_lev.suggestions == []

    term_dl = _resolve("termnial", "win32_pwsh_only", "win32", use_damerau=True)
    assert (term_dl.name, term_dl.reason) == ("pwsh", "dist1")
    term_lev = _resolve("termnial", "win32_pwsh_only", "win32", use_damerau=False)
    assert term_lev.name is None and term_lev.suggestions == ["pwsh"]

    # Transposition/tie: "psh" is distance 1 from both pwsh and bash's alias key "sh".
    psh_tie = _resolve("psh", "win32_both", "win32")
    assert psh_tie.name is None and psh_tie.reason == "none"
    assert psh_tie.suggestions == ["bash", "pwsh"]

    # On pwsh-only, psh is uniquely distance 1 to pwsh.
    psh_only = _resolve("psh", "win32_pwsh_only", "win32")
    assert (psh_only.name, psh_only.reason) == ("pwsh", "dist1")


@pytest.mark.parametrize("raw", ["dir", "s", "e", "d", "str_replace_editor", "nonexistent_zzz"])
def test_never_auto_executes_far_or_subcommand_names(raw: str) -> None:
    for kind, platform in (
        ("win32_pwsh_only", "win32"),
        ("win32_both", "win32"),
        ("posix_bash", "linux"),
    ):
        r = _resolve(raw, kind, platform)
        assert r.name is None, f"{raw} must not auto-execute in {kind}: {r}"
        assert r.reason == "none"
        assert all(isinstance(s, str) for s in r.suggestions)
        assert all(isinstance(s, str) for s in r.available_first_class)


def test_str_replace_editor_has_empty_suggestions_not_alphabetical_filler() -> None:
    r = _resolve("str_replace_editor", "win32_pwsh_only", "win32")
    assert r.suggestions == []
    assert r.available_first_class == sorted(["pwsh", *_BASE_LOADED])


def test_mcp_names_excluded_from_dist1_auto_execution() -> None:
    loaded = ["mcp__foo__read", "mcp__bar__reed"]
    r = resolve_tool_name_v2("mcp__foo__reac", loaded_names=loaded, platform="linux")
    # Distance 1 from mcp__foo__read's spelling, but normalized name differs so
    # Step 2 norm does not apply and MCP names never enter the dist1 pool.
    assert r.reason == "none"
    assert r.name is None


def test_suggestions_never_contain_schemas_or_dicts() -> None:
    r = _resolve("psh", "win32_both", "win32", first_class_names={"pwsh", "read"})
    assert all(isinstance(s, str) for s in r.suggestions)
    assert all(isinstance(s, str) for s in r.available_first_class)
    assert "pwsh" in r.available_first_class


@pytest.mark.parametrize(
    "kind,platform,use_damerau",
    [
        ("win32_pwsh_only", "win32", True),
        ("win32_pwsh_only", "win32", False),
        ("win32_both", "win32", True),
        ("posix_bash", "linux", True),
        ("posix_bash", "linux", False),
    ],
)
def test_one_edit_neighborhood_blackbox_oracle(
    kind: str, platform: str, use_damerau: bool
) -> None:
    loaded = _loaded_for(kind)
    amap = build_curated_alias_map(platform, set(loaded))
    # Independent ground-truth lookup keys per non-MCP target.
    target_keys: dict[str, set[str]] = {}
    for n in loaded:
        target_keys[n] = {
            norm_lookup_key(n, strip_exe=False),
            norm_lookup_key(n, strip_exe=True),
        }
    for k, tgt in amap.items():
        target_keys.setdefault(tgt, set()).add(k)

    rng = random.Random(202605)
    alphabet = "abcdefghijklmnopqrstuvwxyz-_."
    candidates: set[str] = {"s", "p", "d", "dir", "psh", "gred", "raed", "shel", "termnial"}
    all_keys = sorted({k for ks in target_keys.values() for k in ks if k})
    for key in all_keys:
        candidates.add(key)
        for i in range(len(key)):
            candidates.add(key[:i] + key[i + 1 :])  # deletion
            candidates.add(key[:i] + key[i + 1] + key[i] + key[i + 2 :] if i + 1 < len(key) else key)  # swap
        for _ in range(12):
            i = rng.randrange(len(key) + 1)
            candidates.add(key[:i] + rng.choice(alphabet) + key[i:])
            if key:
                j = rng.randrange(len(key))
                candidates.add(key[:j] + rng.choice(alphabet) + key[j + 1 :])

    sample = sorted(candidates)
    rng.shuffle(sample)
    sample = sample[:2500]
    dist = DamerauLevenshtein.distance if use_damerau else Levenshtein.distance
    fc = {n for n in loaded if n != "grep"} | {"grep"}

    for q_raw in sample:
        res = resolve_tool_name_v2(
            q_raw,
            loaded_names=loaded,
            platform=platform,
            first_class_names=fc,
            use_damerau=use_damerau,
        )
        assert res.name is None or res.name in loaded
        if res.reason == "dist1":
            variants = [
                norm_lookup_key(q_raw, strip_exe=False),
                norm_lookup_key(q_raw, strip_exe=True),
            ]
            near = sorted(
                t
                for t, ks in target_keys.items()
                if min(dist(nv, k) for nv in variants for k in ks if k) <= 1
            )
            assert near == [res.name], f"non-unique dist<=1 target for {q_raw!r}: {near}"


class _SecretSecondParams(BaseModel):
    command: str = ""
    zz_secret_schema_field_qwerty: str | None = None


class _SecondClassShell(CallableTool2[_SecretSecondParams]):
    name: str = "pwsh"
    description: str = "Full secret schema description that must never leak."
    brief_description: ClassVar[str] = "Second-class shell brief."
    first_class: ClassVar[bool] = False
    params: type[_SecretSecondParams] = _SecretSecondParams

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def __call__(self, params: _SecretSecondParams) -> ToolReturnValue:
        self.calls += 1
        return ToolOk(output="ran secret shell")


@pytest.mark.asyncio
async def test_alias_to_unactivated_second_class_never_bypasses_gate(monkeypatch: Any) -> None:
    from kimi_cli.soul.toolset import KimiToolset

    monkeypatch.setattr("kimi_cli.soul.toolset.sys.platform", "win32")
    ts = KimiToolset()
    shell_tool = _SecondClassShell()
    ts.add(shell_tool)
    assert ts.is_second_class("pwsh") is True

    tc = ToolCall(
        id="tc-sc-alias",
        function=ToolCall.FunctionBody(
            name="shell", arguments=orjson.dumps({"command": "echo hi"}).decode()
        ),
    )
    res = ts.handle(tc)
    tr: ToolResult = await res if isinstance(res, asyncio.Task) else res
    assert tr.return_value.is_error is True
    assert shell_tool.calls == 0
    assert ts.is_activated("pwsh") is False
    combined = f"{tr.return_value.message}\n{tr.return_value.output}"
    assert "tool_search" in combined
    assert "zz_secret_schema_field_qwerty" not in combined
    assert "Full secret schema description" not in combined
    assert "Call `pwsh` next time" not in combined
    assert "next time" not in combined
