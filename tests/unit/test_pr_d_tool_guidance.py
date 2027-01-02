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


_SECOND_CLASS_MARKERS = (
    "apply_patch",
    "broadcast",
    "browser_use",
    "computer_use",
    "code_intel",
    "recall",
    "SECOND-CLASS-FULL-DESCRIPTION-MUST-NOT-LEAK",
    "second_class_only_param_xyz",
)

# Per-tool parameter docs already carried by the wire JSON schemas for these.
_FILE_TOOL_DOC_MARKERS = (
    "`read`",
    "`grep`",
    "`edit`",
    "`write`",
    "file_path",
    "old_string",
    "new_string",
    "replace_all",
    "match_mode",
    "output_mode",
    "files_with_matches",
    "pass `file_path`",
    'mode="append"',
    "overwrites whole files",
)


def _assert_clean_guidance(text: str) -> None:
    risky_re = _risky_re()
    assert risky_re.search(text) is None, f"risky word in guidance: {risky_re.search(text)}"
    for pin in _NEGATIVE_PINS:
        assert pin not in text, f"negative-pin substring leaked: {pin!r}"
    assert "{" not in text and "}" not in text, f"stray braces in guidance: {text!r}"
    for marker in _SECOND_CLASS_MARKERS:
        assert marker not in text, f"second-class marker leaked: {marker!r}"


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
        assert 140 <= len(text) <= 550, f"{len(text)} chars outside [140, 550]: {text}"
        assert 200 <= len(text) <= 480, f"{len(text)} chars outside [200, 480]: {text}"
        lines = text.splitlines()
        assert len(lines) == (4 if has_deferred else 3)
        assert lines[1] == (
            "- Run independent tool calls in one turn for parallel execution; "
            "defer calls that depend on earlier results."
        )
        _assert_clean_guidance(text)
        # File-tool parameter docs are deduplicated against wire schemas.
        for marker in _FILE_TOOL_DOC_MARKERS:
            assert marker not in text, f"duplicated param doc {marker!r} in {text!r}"
        # Changing grep/edit/write schema shapes never changes the guidance text.
        ref = build_tool_guidance(
            first_class_schemas=_synthetic_schemas(
                shell=shell,
                has_wd=has_wd,
                timeout_default=t_def,
                grep_default="content",
                edit_canonical=True,
                write_mode=True,
            ),
            shell_name=shell,
            shell_tool_obj=SimpleNamespace(timeout_promotes_to_background=promotes),
            has_deferred_tools=has_deferred,
        )
        assert text == ref

        # Feature-branch correctness for shell, working-dir key, timeout, background.
        assert f"`timeout` default {t_def}s" in text
        if shell == "bash":
            assert "`bash` takes `command`" in text and "POSIX" in text
            assert "`pwsh`" not in text
            # _synthetic_schemas exposes `cwd` for bash when has_wd is True.
            assert ("`cwd`" in text) is has_wd
            assert "`workdir`" not in text
            assert ("cd <dir> &&" in text) is (not has_wd)
            assert "Set-Location" not in text
        else:
            assert "`pwsh` takes `command` (PowerShell:" in text
            for syntax_token in ("`$env:NAME`", "`$null`/`Out-Null`", "`cmd /c` not `cmd //c`"):
                assert syntax_token in text
            assert "`bash`" not in text
            assert ("`workdir`" in text) is has_wd
            assert "`cwd`" not in text
            assert ("Set-Location <dir>;" in text) is (not has_wd)
            assert "cd <dir> &&" not in text
        if promotes:
            assert "running past timeout moves to background" in text
            assert 'mode="send"' not in text
            assert "job_output" in text
        else:
            # _synthetic_schemas always exposes `mode` on the shell schema.
            assert "running past timeout moves to background" not in text
            assert 'mode="send"' in text
            assert "job_output" in text
        assert ("Deferred tools" in text) is has_deferred
        assert ("tool_search(exact_name=...)" in text) is has_deferred
        assert text.count("tool_search(exact_name=...)") == (1 if has_deferred else 0)


@pytest.mark.parametrize("shell", ["pwsh", "bash"])
@pytest.mark.parametrize("wd_keys", [(), ("workdir",), ("cwd",), ("workdir", "cwd")])
@pytest.mark.parametrize("promotes,has_mode", [(True, True), (False, True), (False, False), (True, False)])
def test_shell_workdir_and_background_derivation_matrix(
    shell: str, wd_keys: tuple[str, ...], promotes: bool, has_mode: bool
) -> None:
    sh_props: dict[str, Any] = {
        "command": {"type": "string"},
        "timeout": {"type": "integer", "default": 77},
    }
    for key in wd_keys:
        sh_props[key] = {"type": "string"}
    if has_mode:
        sh_props["mode"] = {"type": "string"}
    schemas = {shell: {"type": "object", "properties": sh_props}}
    text = build_tool_guidance(
        first_class_schemas=schemas,
        shell_name=shell,
        shell_tool_obj=SimpleNamespace(timeout_promotes_to_background=promotes),
        has_deferred_tools=False,
    )
    assert 200 <= len(text) <= 480
    _assert_clean_guidance(text)
    assert f"`timeout` default 77s" in text
    assert "Deferred tools" not in text
    if "workdir" in wd_keys:
        assert "`workdir`" in text and "`cwd`" not in text
    elif "cwd" in wd_keys:
        assert "`cwd`" in text and "`workdir`" not in text
    elif shell == "pwsh":
        assert "Set-Location <dir>;" in text
        assert "`workdir`" not in text and "`cwd`" not in text
    else:
        assert "cd <dir> &&" in text
        assert "`workdir`" not in text and "`cwd`" not in text

    if promotes:
        assert "running past timeout moves to background" in text
        assert 'mode="send"' not in text
        assert "job_output" in text
    elif has_mode:
        assert 'mode="send"' in text
        assert "running past timeout moves to background" not in text
        assert "job_output" in text
    else:
        # No background capability advertised when neither flag nor mode exists.
        assert "job_output" not in text
        assert 'mode="send"' not in text
        assert "background" not in text


def test_build_tool_guidance_without_shell_or_deferred_is_minimal() -> None:
    schemas = {
        "read": {"type": "object", "properties": {"file_path": {}}},
        "grep": {"type": "object", "properties": {"pattern": {}}},
    }
    text = build_tool_guidance(
        first_class_schemas=schemas,
        shell_name="bash",
        shell_tool_obj=None,
        has_deferred_tools=False,
    )
    assert text == (
        "# Tool guidance\n"
        "- Run independent tool calls in one turn for parallel execution; "
        "defer calls that depend on earlier results."
    )
    _assert_clean_guidance(text)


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
    assert 140 <= len(text) <= 550
    assert "`cwd`" in text
    assert "`workdir`" not in text
    assert "cd <dir> &&" not in text
    assert 'mode="send"' in text
    assert "`timeout` default 45s" in text
    _assert_clean_guidance(text)

    # Requested shell_name absent -> falls back to available first-class shell.
    pwsh_schemas = {
        "pwsh": {
            "properties": {"command": {}, "timeout": {"default": 60}},
        }
    }
    fallback_text = build_tool_guidance(
        first_class_schemas=pwsh_schemas,
        shell_name="bash",
        shell_tool_obj=None,
        has_deferred_tools=False,
    )
    assert 140 <= len(fallback_text) <= 550
    assert "`pwsh` takes `command` (PowerShell:" in fallback_text
    assert "default 60s" in fallback_text
    assert "Set-Location <dir>;" in fallback_text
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
    # Real schema facts still hold, but are left to the wire schemas instead of
    # being repeated in '# Tool guidance'.
    assert schemas["grep"]["properties"]["output_mode"]["default"] == "content"
    assert "mode" not in schemas["write"]["properties"]
    # write still accepts hidden mode="append" for compatibility (not advertised).
    assert WriteFile.params.model_validate(
        {"file_path": "a.txt", "content": "x", "mode": "append"}
    ).mode == "append"
    for marker in _FILE_TOOL_DOC_MARKERS:
        assert marker not in text, f"file-tool schema doc repeated: {marker!r}"

    # bash timeout default, workdir key and timeout promotion match real Bash.
    bprops = schemas["bash"]["properties"]
    assert bprops["timeout"]["default"] == 120
    assert Bash.timeout_promotes_to_background is True
    assert f"`timeout` default {bprops['timeout']['default']}s" in text
    assert ("`workdir`" in text) is ("workdir" in bprops)
    assert "running past timeout moves to background" in text
    assert 'mode="send"' not in text
    assert "job_output" in text
    assert "Deferred tools" in text and "tool_search(exact_name=...)" in text
    assert 200 <= len(text) <= 480
    _assert_clean_guidance(text)

    # Real Powershell schema + ClassVar also derive cleanly.
    pwsh_props = _parameters_schema(Powershell.params)["properties"]
    pwsh_text = build_tool_guidance(
        first_class_schemas={"pwsh": _parameters_schema(Powershell.params)},
        shell_name="pwsh",
        shell_tool_obj=Powershell,
        has_deferred_tools=False,
    )
    assert "`pwsh` takes `command` (PowerShell:" in pwsh_text
    assert f"`timeout` default {pwsh_props['timeout']['default']}s" in pwsh_text
    assert "running past timeout moves to background" in pwsh_text
    assert "Deferred tools" not in pwsh_text
    assert 200 <= len(pwsh_text) <= 480
    _assert_clean_guidance(pwsh_text)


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
    assert "running past timeout moves to background" in t_promote
    assert 'mode="send"' not in t_promote
    assert "job_output" in t_promote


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


_WRAP_UP_CLAUSE = (
    "Once a targeted test passes after your last edit, stop — do not re-run it "
    "or the full suite; if context compacts or approaches its soft ceiling, "
    "wrap up and report immediately."
)


def test_worker_prompt_soft_ceiling_wrap_up_and_compact_tools_block(tmp_path: Path) -> None:
    def render(*, wg: bool, tg: bool) -> str:
        prompt_fn = get_system_prompt(
            work_dir=tmp_path,
            agent_role=SystemPromptType.Worker,
            max_system_prompt_tokens=10_000,
        )
        return prompt_fn(_make_runtime(tmp_path, wg=wg, tg=tg))

    p_both = render(wg=True, tg=True)
    p_wg_only = render(wg=True, tg=False)
    p_tg_only = render(wg=False, tg=True)

    for prompt in (p_both, p_wg_only, p_tg_only):
        assert _risky_re().search(prompt) is None
        assert prompt.endswith("</env>")

    # Soft-ceiling wrap-up guidance rides worker_guidance and preserves the pin.
    assert _WRAP_UP_CLAUSE in p_both
    assert _WRAP_UP_CLAUSE in p_wg_only
    assert "Once a targeted test passes after your last edit, stop" in p_both
    assert "Once a targeted test passes" not in p_tg_only

    # When '# Tool guidance' is active, '# Tools' is <= 2 lines and does not
    # repeat working-dir parameter names already covered by shell guidance.
    tools_section = p_both[
        p_both.index("# Tools") : p_both.index("\n\nSoftware engineer assistant:")
    ]
    tools_head = tools_section[: tools_section.index("# Tool guidance")]
    assert len([line for line in tools_head.splitlines() if line.strip()]) <= 2
    assert "`cwd`/`workdir` sets the working directory." not in tools_section
    assert "pass `file_path`" not in tools_section
    assert len(tools_section) < 650
    assert len(p_both) < 3_200
    assert p_both.count("tool_search(exact_name=...)") == 1

    # Without '# Tool guidance', _TOOL_CONVENTIONS stays clean and concise.
    assert "# Tool guidance" not in p_wg_only
    assert "`wait_for_pattern`" in p_wg_only
    assert "Long outputs fold" in p_wg_only
    assert len(p_wg_only) < 2_600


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
