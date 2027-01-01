"""Unit tests for PR-D: dynamic ``# Tool guidance`` and ``<env>`` tail placement."""

from __future__ import annotations

import importlib.util
import itertools
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from kimi_cli.config import LoopControl
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.file.bash.bash_tool import Bash, BashParams
from kimi_cli.tools.file.bash.pwsh_tool import Powershell, PowershellParams
from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.grep_local import Grep
from kimi_cli.tools.file.read import ReadFile
from kimi_cli.tools.file.write import WriteFile
from kimix.utils.system_prompt import SystemPromptType, get_system_prompt
from kimix.utils.tool_guidance import build_tool_guidance, resolve_first_class_shell_and_schemas
from kosong.tooling import CallableTool2, ToolOk, _parameters_schema


def _risky_re():
    path = Path(__file__).resolve().parents[1] / "test_prompt_safety_vocab.py"
    spec = importlib.util.spec_from_file_location("_pr_d_safety_vocab_ref", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._RISKY_RE


_NEGATIVE_PINS = (
    "Don't repeat yourself.",
    "Persist until done",
    "Verify with tests",
    "Once a targeted test passes",
    "never ask",
    "AGENTS.md",
    "CLAUDE.md",
    "todo_list",
    "todo_*",
    "self-contained final result",
    "give up early",
    "Yolo",
    "Sub-Agent:",
)


def _assert_clean_guidance(text: str) -> None:
    risky_re = _risky_re()
    assert risky_re.search(text) is None, f"risky word in guidance: {risky_re.search(text)}"
    for pin in _NEGATIVE_PINS:
        assert pin not in text, f"negative-pin substring leaked: {pin!r}"
    assert "{" not in text and "}" not in text, f"stray braces in guidance: {text!r}"


def _synthetic_schemas(
    *,
    shell: str,
    has_wd: bool,
    timeout_default: int,
    grep_default: str,
    edit_canonical: bool,
    write_mode: bool,
) -> dict[str, Any]:
    if edit_canonical:
        edit_schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "default": False},
            },
            "required": ["file_path", "old_string", "new_string"],
        }
    else:
        edit_schema = {
            "type": "object",
            "properties": {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "edits": {"type": "array"},
            },
            "required": ["file_path"],
        }
    write_props: dict[str, Any] = {
        "file_path": {"type": "string"},
        "content": {"type": "string"},
    }
    if write_mode:
        write_props["mode"] = {"type": "string", "default": "overwrite"}
    sh_props: dict[str, Any] = {
        "command": {"type": "string"},
        "timeout": {"type": "integer", "default": timeout_default},
        "mode": {"type": "string", "default": "execute"},
    }
    if has_wd:
        sh_props["workdir" if shell == "pwsh" else "cwd"] = {"type": "string"}
    return {
        "read": {
            "type": "object",
            "properties": {"file_path": {}, "offset": {}, "limit": {}},
            "required": ["file_path"],
        },
        "grep": {
            "type": "object",
            "properties": {
                "pattern": {},
                "include": {},
                "path": {},
                "output_mode": {"default": grep_default},
            },
            "required": ["pattern"],
        },
        "edit": edit_schema,
        "write": {"type": "object", "properties": write_props},
        shell: {"type": "object", "properties": sh_props},
    }


# ---------------------------------------------------------------------------
# 1. Exhaustive 256-combination matrix over build_tool_guidance
# ---------------------------------------------------------------------------


def test_build_tool_guidance_256_combination_matrix() -> None:
    axes = list(
        itertools.product(
            ("bash", "pwsh"),                # shell_name
            (False, True),                   # has_wd
            (30, 120),                       # timeout default
            ("files_with_matches", "content"),  # grep default
            (False, True),                   # edit canonical old/new contract
            (False, True),                   # write mode visible
            (False, True),                   # timeout_promotes_to_background
            (False, True),                   # has_deferred_tools
        )
    )
    assert len(axes) == 256
    risky_re = _risky_re()
    for (
        shell,
        has_wd,
        t_def,
        g_def,
        edit_ok,
        w_mode,
        promotes,
        has_deferred,
    ) in axes:
        schemas = _synthetic_schemas(
            shell=shell,
            has_wd=has_wd,
            timeout_default=t_def,
            grep_default=g_def,
            edit_canonical=edit_ok,
            write_mode=w_mode,
        )
        shell_obj = SimpleNamespace(timeout_promotes_to_background=promotes)
        text = build_tool_guidance(
            first_class_schemas=schemas,
            shell_name=shell,
            shell_tool_obj=shell_obj,
            has_deferred_tools=has_deferred,
        )
        assert text.startswith("# Tool guidance\n- Run independent tool calls in one turn")
        assert 750 <= len(text) <= 1350, f"{len(text)} chars outside [750, 1350]: {text}"
        assert risky_re.search(text) is None
        for pin in _NEGATIVE_PINS:
            assert pin not in text
        assert "{" not in text and "}" not in text
        # Feature-branch correctness.
        assert (f"default {t_def})." in text) or (f"default {t_def});" in text)
        assert ("default `content` mode" in text) is (g_def == "content")
        assert ("must match once unless `replace_all=true`" in text) is edit_ok
        assert ('use `mode="append"` to append' in text) is w_mode
        if promotes:
            assert "move to background" in text
            assert 'Start background commands with `mode="send"`' not in text
        else:
            assert "move to background" not in text
            assert 'Start background commands with `mode="send"`' in text
        assert ("must be unlocked" in text) is has_deferred
        if shell == "bash":
            assert "`bash` takes `command` (POSIX syntax)" in text
            assert ("`cwd` sets this call's directory." in text) is has_wd
            if not has_wd:
                assert "cd <dir> && ..." in text
        else:
            assert "`pwsh` takes `command` (PowerShell:" in text
            assert ("`workdir` (alias `cwd`)" in text) is has_wd
            if not has_wd:
                assert "Set-Location <dir>;" in text


def test_build_tool_guidance_cwd_only_bash_and_shell_fallback() -> None:
    schemas = _synthetic_schemas(
        shell="bash",
        has_wd=False,
        timeout_default=45,
        grep_default="files_with_matches",
        edit_canonical=False,
        write_mode=False,
    )
    # bash exposing only `cwd` (not `workdir`) mentions `cwd`.
    sh_props = schemas["bash"]["properties"]
    sh_props["cwd"] = {"type": "string"}
    text = build_tool_guidance(
        first_class_schemas=schemas, shell_name="bash", shell_tool_obj=None
    )
    assert "`cwd` sets this call's directory." in text
    assert "`workdir` sets this call's directory." not in text
    assert 'Start background commands with `mode="send"`' in text
    _assert_clean_guidance(text)

    # Requested shell_name absent -> falls back to available first-class shell.
    pwsh_schemas = {
        "pwsh": {
            "properties": {"command": {}, "timeout": {"default": 60}},
        }
    }
    fallback_text = build_tool_guidance(
        first_class_schemas=pwsh_schemas, shell_name="bash", shell_tool_obj=None
    )
    assert "`pwsh` takes `command`" in fallback_text
    assert "default 60" in fallback_text
    _assert_clean_guidance(fallback_text)


# ---------------------------------------------------------------------------
# 2. <env> tail placement + KimiSoul._build_live_system_prompt LCP
# ---------------------------------------------------------------------------


class _StubTool(CallableTool2[Any]):
    description: str = "Stub tool."

    def __init__(self, name: str, params: type[BaseModel]):
        super().__init__(name=name, description=f"{name} stub tool.", params=params)

    async def __call__(self, params: Any) -> Any:
        return ToolOk(output="ok")


class _SecretParams(BaseModel):
    second_class_only_param_xyz: str = ""


class _SecondClassStub(CallableTool2[_SecretParams]):
    name: str = "apply_patch"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Apply a multi-file patch."
    description: str = "SECOND-CLASS-FULL-DESCRIPTION-MUST-NOT-LEAK"
    params: type[_SecretParams] = _SecretParams

    async def __call__(self, params: _SecretParams) -> Any:
        return ToolOk(output="ok")


def _build_worker_toolset() -> KimiToolset:
    ts = KimiToolset()
    for name, cls in (
        ("bash", Bash),
        ("read", ReadFile),
        ("edit", EditFile),
        ("write", WriteFile),
        ("grep", Grep),
    ):
        ts.add(_StubTool(name, cls.params), source="builtin")
    ts.add(_SecondClassStub(), source="builtin")
    return ts


def _make_runtime(
    work_dir: Path,
    *,
    wg: bool = True,
    tg: bool = True,
    toolset: Any = None,
    shell: str | None = None,
) -> SimpleNamespace:
    builtin_kwargs: dict[str, Any] = {
        "KIMI_WORK_DIR": work_dir,
        "KIMI_SKILLS": "",
        "KIMI_OS": "Windows",
    }
    if shell is not None:
        builtin_kwargs["KIMI_SHELL"] = shell
    runtime = SimpleNamespace(
        builtin_args=SimpleNamespace(**builtin_kwargs),
        session=SimpleNamespace(dir=work_dir, id="s", custom_data={}),
        config=SimpleNamespace(
            loop_control=SimpleNamespace(
                worker_guidance_enabled=wg,
                tool_guidance_enabled=tg,
            )
        ),
    )
    if toolset is not None:
        runtime._kx_toolset = toolset
    return runtime


def _make_soul_for_live_prompt(
    base_prompt: str, toolset: Any, snapshot: str | None
) -> KimiSoul:
    soul = object.__new__(KimiSoul)
    soul._agent = SimpleNamespace(  # type: ignore[attr-defined]
        get_system_prompt=lambda: base_prompt,
        toolset=toolset,
    )
    soul._loop_control = SimpleNamespace(  # type: ignore[attr-defined]
        tool_search_catalog_max_tokens=2_000,
        repomem_session_snapshot_enabled=snapshot is not None,
    )
    soul._repomem_session_snapshot_computed = True  # type: ignore[attr-defined]
    soul._repomem_session_snapshot = snapshot  # type: ignore[attr-defined]
    return soul


def _lcp_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


def test_env_tail_and_live_prompt_lcp_across_work_dirs_and_pids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    toolset = _build_worker_toolset()
    snapshot = "<repomem-snapshot>\nstatic session memory facts\n</repomem-snapshot>"
    pid_holder = [11111]
    monkeypatch.setattr(os, "getpid", lambda: pid_holder[0])

    base_root = tmp_path / "benchmark_workspaces_root"
    wd1 = base_root / "hash_a1b2c3d4_task_one" / "work"
    wd2 = base_root / "hash_e5f6a7b8_task_two" / "work"

    prompts: list[str] = []
    for wd, pid in ((wd1, 11111), (wd2, 42424)):
        pid_holder[0] = pid
        prompt_fn = get_system_prompt(
            work_dir=wd, agent_role=SystemPromptType.Worker, max_system_prompt_tokens=10_000
        )
        runtime = _make_runtime(wd, wg=True, tg=True, toolset=toolset)
        base = prompt_fn(runtime)
        # Raw get_system_prompt Worker output ends with <env>...</env>.
        assert base.endswith("</env>")
        env_block = base[base.rfind("<env>") :]
        assert "OS:" in env_block and "WORK DIR:" in env_block and str(wd) in env_block
        assert f"- PID {pid}: NEVER stop your own process." in env_block

        live = _make_soul_for_live_prompt(base, toolset, snapshot)._build_live_system_prompt()
        # <env> remains the very last block, after catalog and snapshot.
        assert live.endswith("</env>")
        assert live.count("<env>") == 1 and live.count("</env>") == 1
        assert (
            live.index("# Tool guidance")
            < live.index("<deferred-tools-catalog>")
            < live.index("<repomem-snapshot>")
            < live.rindex("<env>")
        )
        prompts.append(live)

    p1, p2 = prompts
    lcp_ratio = _lcp_len(p1, p2) / min(len(p1), len(p2))
    assert lcp_ratio > 0.90, f"cross-task LCP ratio too low: {lcp_ratio:.3f}"

    # Legacy prompt without <env> falls back to appending catalog at the end.
    legacy_soul = _make_soul_for_live_prompt("Legacy prompt.", toolset, None)
    legacy_live = legacy_soul._build_live_system_prompt()
    assert legacy_live.startswith("Legacy prompt.\n\n<deferred-tools-catalog>")
    assert legacy_live.endswith("</deferred-tools-catalog>")
    assert "<env>" not in legacy_live


# ---------------------------------------------------------------------------
# 3. Feature-detection accuracy on real schemas + toolset resolution
# ---------------------------------------------------------------------------


def test_feature_detection_against_real_tool_schemas() -> None:
    schemas = {
        "read": _parameters_schema(ReadFile.params),
        "edit": _parameters_schema(EditFile.params),
        "write": _parameters_schema(WriteFile.params),
        "grep": _parameters_schema(Grep.params),
        "bash": _parameters_schema(Bash.params),
    }
    text = build_tool_guidance(
        first_class_schemas=schemas, shell_name="bash", shell_tool_obj=Bash
    )
    # grep default is content in current schema.
    assert schemas["grep"]["properties"]["output_mode"]["default"] == "content"
    assert "default `content` mode gives lines grouped by file" in text
    # edit 4-param canonical contract in current schema.
    assert "must match once unless `replace_all=true`; miss or multiple matches never write." in text
    assert "`match_mode` belongs in `edits` items" not in text
    # write hides mode in schema -> do not advertise mode="append".
    assert "mode" not in schemas["write"]["properties"]
    assert 'use `mode="append"` to append' not in text
    assert "overwrites whole files verbatim" in text
    # write still accepts hidden mode="append" for compatibility (not advertised).
    assert WriteFile.params.model_validate(
        {"file_path": "a.txt", "content": "x", "mode": "append"}
    ).mode == "append"
    # bash timeout default and visible workdir key match real BashParams (S-A).
    assert schemas["bash"]["properties"]["timeout"]["default"] == 120
    assert "default 120" in text
    assert "`workdir` sets this call's directory." in text
    assert "Commands still running at `timeout` move to background" in text
    assert "`read`: pass `file_path`" in text
    _assert_clean_guidance(text)


def test_timeout_promotes_classvar_flags_and_non_pydantic_leak() -> None:
    assert Bash.timeout_promotes_to_background is True
    assert Powershell.timeout_promotes_to_background is True
    assert "timeout_promotes_to_background" not in BashParams.model_fields
    assert "timeout_promotes_to_background" not in PowershellParams.model_fields
    assert "timeout_promotes_to_background" not in _parameters_schema(Bash.params)["properties"]
    assert "timeout_promotes_to_background" not in _parameters_schema(Powershell.params)["properties"]

    bash_schema = {"bash": {"properties": {"command": {}, "timeout": {"default": 30}, "mode": {}}}}
    promote_obj = SimpleNamespace(timeout_promotes_to_background=True)
    t_promote = build_tool_guidance(
        first_class_schemas=bash_schema, shell_name="bash", shell_tool_obj=promote_obj
    )
    assert "Commands still running at `timeout` move to background" in t_promote
    assert 'Start background commands with `mode="send"`' not in t_promote


def test_resolve_first_class_shell_and_schemas_toolset_and_fallback() -> None:
    # Real KimiToolset: bash first-class, pwsh second-class -> bash chosen and
    # second-class schemas never appear in first_class_schemas.
    ts = _build_worker_toolset()
    ts.add(
        _StubTool("pwsh", Powershell.params), source="builtin"
    )
    ts.mark_second_class(["pwsh"])
    rt = SimpleNamespace(
        builtin_args=SimpleNamespace(KIMI_SHELL="pwsh"), _kx_toolset=ts
    )
    schemas, shell_name, shell_obj, has_deferred = resolve_first_class_shell_and_schemas(rt)
    assert shell_name == "bash"
    assert "bash" in schemas and "pwsh" not in schemas
    assert "apply_patch" not in schemas
    assert "second_class_only_param_xyz" not in str(schemas)
    assert shell_obj is ts.find("bash")
    assert has_deferred == (bool(ts.deferred_tools) and ts.find("tool_search") is not None)
    assert has_deferred is True

    guidance = build_tool_guidance(
        first_class_schemas=schemas,
        shell_name=shell_name,
        shell_tool_obj=shell_obj,
        has_deferred_tools=has_deferred,
    )
    assert "second_class_only_param_xyz" not in guidance
    assert "SECOND-CLASS-FULL-DESCRIPTION-MUST-NOT-LEAK" not in guidance
    assert "`apply_patch`" not in guidance

    # Only pwsh first-class -> pwsh selected.
    ts2 = KimiToolset()
    ts2.add(_StubTool("pwsh", Powershell.params), source="builtin")
    schemas2, shell2, _, has_def2 = resolve_first_class_shell_and_schemas(
        SimpleNamespace(_kx_toolset=ts2)
    )
    assert shell2 == "pwsh" and "pwsh" in schemas2 and "bash" not in schemas2
    assert has_def2 is False  # no deferred tools in ts2

    # Lookup via runtime.agent.toolset also works.
    _, shell3, _, _ = resolve_first_class_shell_and_schemas(
        SimpleNamespace(agent=SimpleNamespace(toolset=ts2))
    )
    assert shell3 == "pwsh"

    # Fallback without real toolset: respects KIMI_SHELL; defaults to pwsh on
    # Windows and bash on POSIX when KIMI_SHELL is unset.
    s_fb, sh_fb, _, def_fb = resolve_first_class_shell_and_schemas(
        SimpleNamespace(builtin_args=SimpleNamespace(KIMI_OS="Windows"))
    )
    assert sh_fb == "pwsh" and "pwsh" in s_fb and def_fb is True
    assert set(s_fb) == {"read", "edit", "write", "grep", "pwsh"}

    s_lin, sh_lin, _, _ = resolve_first_class_shell_and_schemas(
        SimpleNamespace(builtin_args=SimpleNamespace(KIMI_OS="Linux"))
    )
    assert sh_lin == "bash" and "bash" in s_lin

    s_wsh, sh_wsh, _, _ = resolve_first_class_shell_and_schemas(
        SimpleNamespace(
            builtin_args=SimpleNamespace(KIMI_OS="Windows", KIMI_SHELL="bash")
        )
    )
    assert sh_wsh == "bash" and "bash" in s_wsh

    s_p, sh_p, _, _ = resolve_first_class_shell_and_schemas(
        SimpleNamespace(builtin_args=SimpleNamespace(KIMI_SHELL="pwsh"))
    )
    assert sh_p == "pwsh" and "pwsh" in s_p and "bash" not in s_p


# ---------------------------------------------------------------------------
# 4. Flag independence, caching stability, non-Worker isolation, ClassVar wiring
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wg", [True, False])
@pytest.mark.parametrize("tg", [True, False])
def test_tool_guidance_and_worker_guidance_independence(wg: bool, tg: bool) -> None:
    lc = LoopControl(worker_guidance_enabled=wg, tool_guidance_enabled=tg)
    assert lc.worker_guidance_enabled is wg and lc.tool_guidance_enabled is tg

    work_dir = Path("C:/ws")
    prompt_fn = get_system_prompt(
        work_dir=work_dir, agent_role=SystemPromptType.Worker, max_system_prompt_tokens=10_000
    )
    prompt = prompt_fn(_make_runtime(work_dir, wg=wg, tg=tg))
    assert ("# Tool guidance" in prompt) is tg
    assert ("Persist until done" in prompt) is wg
    assert ("Verify with tests" in prompt) is wg
    assert ("Don't repeat yourself." in prompt) is wg
    assert "tool_search(exact_name=...)" in prompt
    assert prompt.endswith("</env>")
    assert "{shell_name}" not in prompt and "{mvn_cmd}" not in prompt and "{shell_script}" not in prompt


@pytest.mark.parametrize("role", [r for r in SystemPromptType if r is not SystemPromptType.Worker])
def test_non_worker_roles_never_get_tool_guidance(
    role: SystemPromptType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "getpid", lambda: 13579)
    p_tg_on = get_system_prompt(
        work_dir=tmp_path, agent_role=role, max_system_prompt_tokens=10_000
    )(_make_runtime(tmp_path, wg=True, tg=True))
    p_tg_off = get_system_prompt(
        work_dir=tmp_path, agent_role=role, max_system_prompt_tokens=10_000
    )(_make_runtime(tmp_path, wg=True, tg=False))
    assert p_tg_on == p_tg_off  # byte-identical: flag has zero effect on non-Worker roles
    assert "# Tool guidance" not in p_tg_on
    assert "Run independent tool calls in one turn" not in p_tg_on


def test_prompt_factory_caches_guidance_across_mid_session_tool_unlocks(tmp_path: Path) -> None:
    ts = _build_worker_toolset()
    prompt_fn = get_system_prompt(
        work_dir=tmp_path, agent_role=SystemPromptType.Worker, max_system_prompt_tokens=10_000
    )
    runtime = _make_runtime(tmp_path, wg=True, tg=True, toolset=ts)
    first = prompt_fn(runtime)
    first_guidance = first[first.index("# Tool guidance") : first.index("\n\nSoftware engineer assistant:")]

    # Simulate mid-session mutations: tool_search activation of deferred tools,
    # new first-class tool added, and shell demotion. The cached guidance and
    # rendered prompt must not change for subsequent renders.
    ts.activate(["apply_patch"])
    ts.add(_StubTool("extra_tool", Bash.params), source="builtin")
    ts.mark_second_class(["bash"])
    runtime.config.loop_control.tool_guidance_enabled = False  # flag flip mid-session also ignored

    second = prompt_fn(runtime)
    assert second == first
    compacting = prompt_fn(runtime, is_compacting=True)
    compact_guidance = compacting[
        compacting.index("# Tool guidance") : compacting.index("\n\nSoftware engineer assistant:")
    ]
    assert compact_guidance == first_guidance
    assert "# Tool guidance" in second


def test_load_agent_runtime_slots_accepts_kx_toolset() -> None:
    # Runtime uses @dataclass(slots=True): _kx_toolset must be a declared field.
    from kimi_cli.soul.agent import Runtime

    assert "_kx_toolset" in Runtime.__dataclass_fields__
    field_info = Runtime.__dataclass_fields__["_kx_toolset"]
    assert field_info.default is None
