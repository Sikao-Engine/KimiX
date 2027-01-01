"""Tests for the shared tool-prompt helpers (plan.md Part 1).

Layer-1 invariant: the four shell/python tools compose their ``description``
and ``Params`` field descriptions from ``kimi_cli.tools.prompt_common`` and the
composed wire text stayed byte-identical to the pre-refactor text through
Layer 2(a).  Layer 2(b) then hoisted the *generic* conventions (head+tail
fold, output dedup, ``rtk``, parameter aliases, ``wait_for_pattern``,
``timeout`` ranges) into the "# Tool Conventions" block of
``kimi-cli/src/kimi_cli/agents/default/system.md`` and deleted those
fragments from the four tools, leaving only tool-specific sentences.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from pydantic import BaseModel, ValidationError

from kimi_cli.tools.prompt_common import (
    accepts_alias_text,
    normalize_mode_validator,
)



class _FakeSession:
    """Minimal stand-in for kimi_cli.session.Session used by tool __init__s."""

    def __init__(self) -> None:
        self.custom_data: dict[str, Any] = {}
        self.custom_config = mock.MagicMock()
        self.custom_config.get.side_effect = lambda key, default=None: (
            {} if key == "config_json" else default
        )


def _build_tools() -> dict[str, Any]:
    """Instantiate the four tools exactly as serialized on Windows.

    ``sys.platform`` is forced to ``"win32"`` so the Windows-specific
    sentences are always appended, keeping the snapshots deterministic on
    every platform.
    """
    from kimi_cli.tools.file import run as rt
    from kimi_cli.tools.file.bash import bash_tool as bt
    from kimi_cli.tools.file.bash import pwsh_tool as pt
    from kimi_cli.tools.file.bash.bash_tool import Bash
    from kimi_cli.tools.file.bash.pwsh_tool import Powershell
    from kimi_cli.tools.file.run import Run
    from kimi_cli.tools.py import python

    session = _FakeSession()
    tools: dict[str, Any] = {}
    with mock.patch.object(bt.sys, "platform", "win32"), mock.patch.object(
        bt, "_should_enable_bash", return_value=True
    ), mock.patch.object(bt, "find_bash", return_value=r"C:\Git\bin\bash.exe"):
        tools["bash"] = Bash(session)
    with mock.patch.object(pt.sys, "platform", "win32"), mock.patch.object(
        pt, "find_pwsh", return_value=r"C:\pwsh\pwsh.exe"
    ), mock.patch.object(pt, "load_desc", return_value="<PWSH_MD>"):
        tools["pwsh"] = Powershell(session)
    tools["python"] = python(session)
    with mock.patch.object(rt, "USE_SYSTEM_SHELL", True), mock.patch.object(
        rt, "USE_SYSTEM_PWSH_ON_WINDOWS", False
    ), mock.patch.object(rt, "find_bash", return_value=None):
        tools["Run"] = Run(session)
    return tools


# ── shared fragment text ──────────────────────────────────────────────────

def test_shared_fragments_identical() -> None:
    """Shared param descriptions must be the same object text in all four tools."""
    from kimi_cli.tools.file.bash.bash_tool import BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
    from kimi_cli.tools.file.run import RunParams
    from kimi_cli.tools.py import Params as PyParams

    def desc(model: type, field: str) -> str:
        return model.model_fields[field].description  # type: ignore[attr-defined]

    # wait_for_pattern / max_lines are byte-identical in all four.
    for field in ("wait_for_pattern", "max_lines"):
        values = {
            name: desc(model, field)
            for name, model in (
                ("bash", BashParams),
                ("pwsh", PowershellParams),
                ("Python", PyParams),
                ("Run", RunParams),
            )
        }
        assert len(set(values.values())) == 1, f"{field} descs diverged: {values}"

    # timeout: python/Run keep the shared factory default 30; PR-E S-A gives
    # shell tools (bash and pwsh) their own default 120 with the same 1..1200 range.
    for model in (PyParams, RunParams):
        assert desc(model, "timeout") == "Timeout in seconds."
    for model in (BashParams, PowershellParams):
        assert desc(model, "timeout") == "Timeout in seconds (default 120, max 1200)."
        tprop = model.model_json_schema()["properties"]["timeout"]
        assert tprop["default"] == 120
        assert (tprop["minimum"], tprop["maximum"]) == (1, 1200)
    assert "timeout" in PowershellParams.model_json_schema()["properties"]
    assert "timeoutMs" not in PowershellParams.model_json_schema()["properties"]

    # task_id: Bash == Powershell (payload 'cmd'); Python uses 'code' + tail.
    assert desc(BashParams, "task_id") == desc(PowershellParams, "task_id")
    assert "'cmd' to stdin" in desc(BashParams, "task_id")
    assert "'code' to stdin" in desc(PyParams, "task_id")
    assert "running a new script" in desc(PyParams, "task_id")
    assert "'command' to stdin" in desc(RunParams, "task_id")

    # deduplicate_output was removed from every running tool (always-on dedup).
    for model in (BashParams, PowershellParams, PyParams, RunParams):
        assert "deduplicate_output" not in model.model_json_schema()["properties"]
        assert "token_kill" not in model.model_json_schema()["properties"]

    # workdir (S-A): Bash and Powershell expose workdir (cwd is a hidden alias);
    # Python has neither; Run keeps its own cwd parameter.
    for model in (BashParams, PowershellParams):
        props = model.model_json_schema()["properties"]
        assert "workdir" in props
        assert "cwd" not in props
        # aliases still map to the field
    assert BashParams.model_validate({"command": "x", "cwd": "a"}).cwd == "a"
    assert PowershellParams.model_validate({"command": "x", "cwd": "a"}).workdir == "a"
    assert "cwd" not in PyParams.model_json_schema()["properties"]
    assert "workdir" not in PyParams.model_json_schema()["properties"]
    assert "cwd" in RunParams.model_json_schema()["properties"]

    # mode: execute/send/interactive modes documented; deprecated aliases are
    # normalized silently and not exposed to the LLM.
    for model in (BashParams, PowershellParams, PyParams):
        assert "'execute'" in desc(model, "mode")
        assert "'send'" in desc(model, "mode")
        assert "'interactive'" in desc(model, "mode")
        assert "(alias: 'run')" not in desc(model, "mode")
        assert "(alias: 'background')" not in desc(model, "mode")
    assert "(alias: 'run')" not in desc(RunParams, "mode")


def test_accepts_alias_text() -> None:
    assert accepts_alias_text("cmd", "command") == "Accepts `cmd` or `command` parameter."
    assert accepts_alias_text("command", "cmd") == "Accepts `command` or `cmd` parameter."
    assert accepts_alias_text("code", "code_file") == "Accepts `code` or `code_file` parameter."
    # field-level prose omits the " parameter" suffix
    assert accepts_alias_text("cmd", "command", word=False) == "Accepts `cmd` or `command`."
    with pytest.raises(ValueError):
        accepts_alias_text("only-one")


def test_normalize_mode_validator() -> None:
    assert normalize_mode_validator({"run_in_background": True}) == {
        "run_in_background": True,
        "mode": "send",
    }
    # `interactive` wins over the legacy background flag when both are sent.
    assert normalize_mode_validator(
        {"run_in_background": True, "interactive": True}
    ) == {"run_in_background": True, "interactive": True, "mode": "interactive"}
    assert normalize_mode_validator({"interactive": True}) == {"interactive": True, "mode": "interactive"}
    assert normalize_mode_validator({"mode": "run"}) == {"mode": "execute"}
    assert normalize_mode_validator({"mode": "background"}) == {"mode": "send"}
    assert normalize_mode_validator({"mode": "execute"}) == {"mode": "execute"}
    # non-dict input passes through untouched
    assert normalize_mode_validator("junk") == "junk"  # type: ignore[arg-type]


# ── Layer-2(b) description snapshots ──────────────────────────────────────

def test_descriptions_unchanged() -> None:
    """Shell descriptions match the PR-E S-A static snapshots; python/Run unchanged."""
    tools = _build_tools()

    bash_win_desc = (
        "Execute a command in Git Bash and return its combined stdout and stderr. "
        "Commands run on Windows in bash using POSIX shell syntax (not PowerShell cmdlets). "
        "Each call starts a fresh shell process; set workdir instead of cd when possible. "
        "Quote paths containing spaces and discard output with /dev/null (never nul). "
        "Prefer read, edit, write, and grep over shell equivalents. "
        "Commands still running after timeout move to the background; monitor them with job_output. "
        "Non-zero exits append Exit code: N at the end."
    )
    assert len(bash_win_desc) == 510
    assert tools["bash"].description == bash_win_desc

    pwsh_strict_desc = (
        "Execute a PowerShell command and return its combined stdout and stderr. "
        "Runs on Windows in PowerShell 7+ (pwsh). Each call starts a fresh shell process; "
        "set workdir instead of Set-Location when possible. Use $env:NAME for variables and "
        "$null or Out-Null (never nul) to discard output. Quote paths with spaces. "
        "Prefer read, edit, write, and grep over shell equivalents. "
        "Commands still running after timeout move to the background; check them with job_output. "
        "Non-zero exits append Exit code: N."
    )
    assert len(pwsh_strict_desc) == 493
    assert tools["pwsh"].description == pwsh_strict_desc

    # _base snapshot must match instance description (no post-super drift) and carry no PID.
    for name in ("bash", "pwsh"):
        assert tools[name].base.description == tools[name].description
        assert f"PID {os.getpid()}" not in tools[name].base.description
        assert "$env:DSH" not in tools[name].base.description
        assert "[sandbox:" not in tools[name].base.description
        assert "[exit code:" not in tools[name].base.description

    assert tools["python"].description == (
        "Execute Python code or a .py file. "
        "mode='ptc' runs Programmatic Tool Calling (loop/batch/filter host tools in one turn, print only the summary): "
        "`tools.<name>(**kw)`, `tools.call(name, **kw)` (for names with `-`/`.`), `tools.batch([(name, args), ...])`, "
        "`tools.signatures()`, `tools.list_names()`, `tools.describe(name)`. "
        "Calls return `ToolCallResult` (`.ok`, `.text`, `.json()`, `.unwrap()`, `.message`, `bool(r)`). "
        "No recursive `python`; second-class/deferred tools need `tool_search` first; "
        "`output_path`/`wait_for_pattern` unsupported in PTC. "
        "Install packages with '<python> -m pip install <pkg>', not bare 'pip install'. "
        "For long runs: mode='send', then task_id=<id> to continue; "
        "wait_for_pattern to block; job_output to monitor."
    )

    assert tools["Run"].description == (
        "Run an executable or bash command. "
        "For long runs: run_in_background=True, then task_id=<id> to continue; "
        "wait_for_pattern to block; job_output to monitor."
    )


def test_bash_windows_description_s_a_contract() -> None:
    """Windows opt-in Bash uses the exact 510-char S-A Git Bash description."""
    from kimi_cli.tools.file.bash import bash_tool as bt

    tools = _build_tools()
    desc = tools["bash"].description
    assert desc == bt._BASH_SA_WINDOWS_DESCRIPTION
    assert len(desc) == 510
    for fragment in (
        "Git Bash",
        "POSIX shell syntax",
        "workdir",
        "/dev/null (never nul)",
        "move to the background",
        "job_output",
        "Exit code: N at the end.",
    ):
        assert fragment in desc, f"Windows bash S-A description missing {fragment!r}"
    assert "\n" not in desc and "auto-fixed" not in desc


def test_bash_non_windows_description_omits_fix_rules() -> None:
    """On POSIX Bash uses the clean POSIX S-A description (no Git Bash-specific text)."""
    from kimi_cli.tools.file.bash import bash_tool as bt
    from kimi_cli.tools.file.bash.bash_tool import Bash

    with mock.patch.object(bt.sys, "platform", "linux"), mock.patch.object(
        bt, "_should_enable_bash", return_value=True
    ), mock.patch.object(bt, "find_bash", return_value="/bin/bash"):
        tool = Bash(_FakeSession())
    assert tool.description == bt._BASH_SA_POSIX_DESCRIPTION
    assert tool.description.startswith(
        "Execute a command in bash and return its combined stdout and stderr using POSIX shell syntax."
    )
    assert "Git Bash" not in tool.description
    assert "auto-fixed" not in tool.description
    assert "Set-Location" not in tool.description


def test_generic_conventions_removed_from_tool_text() -> None:
    """Layer 2(b) + S-A: generic conventions removed; shell schemas slim to 3 params."""
    tools = _build_tools()
    for name, tool in tools.items():
        desc = tool.description
        assert "head+tail fold" not in desc
        assert "token_kill" not in desc
        assert "`rtk`" not in desc and "rtk " not in desc
        assert "`cwd`/`workdir` sets" not in desc
        assert "Accepts `cmd` or `command` parameter" not in desc
        assert "Accepts `command` or `cmd` parameter" not in desc
        schema = tool.params.model_json_schema()
        assert schema["properties"]["timeout"]["description"]
        if name in ("bash", "pwsh"):
            assert set(schema["properties"]) == {"command", "workdir", "timeout"}
            assert schema["required"] == ["command"]
            # Hidden compatibility fields still exist as model fields.
            for hidden in ("mode", "task_id", "wait_for_pattern", "max_lines"):
                assert hidden in tool.params.model_fields
        else:
            assert schema["properties"]["max_lines"]["description"] == "Max lines to return. None = unlimited."
            assert schema["properties"]["wait_for_pattern"]["description"] == "Pattern to wait for in the tool output."


def test_conventions_block_in_system_prompt() -> None:
    """The generic conventions live once in the default system prompt."""
    system_md = (
        Path(__file__).resolve().parents[3]
        / "kimi-cli" / "src" / "kimi_cli" / "agents" / "default" / "system.md"
    )
    text = system_md.read_text(encoding="utf-8")
    assert "# Tool Conventions" in text
    for fragment in (
        "head+tail fold",
        "deduplicated automatically",
        "Parameter aliases",
        "`wait_for_pattern`",
        "`timeout`",
        "Working directory",
        "The `Run` and `bash` tools accept `cwd`/`workdir` to choose the working directory",
        "`bash` validates that it is an existing directory before spawning",
    ):
        assert fragment in text, f"conventions block missing: {fragment}"
    # Removed params are no longer documented as opt-outs.
    assert "deduplicate_output=False" not in text
    assert "`cwd`/`workdir` sets" not in text
    # rtk is disabled by default: the prompt must not steer the model to it.
    assert "`rtk`" not in text and "rtk <" not in text


# ── shared validators ─────────────────────────────────────────────────────

def test_validators_shared() -> None:
    """``_normalize_mode`` behaves identically across the three Params models."""
    from kimi_cli.tools.file.bash.bash_tool import BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
    from kimi_cli.tools.py import Params as PyParams

    models = (BashParams, PowershellParams, PyParams)
    for model in models:
        payload = {"cmd": "x"} if model is not PyParams else {"code": "x"}
        assert model.model_validate({**payload, "interactive": True}).mode == "interactive"
        assert model.model_validate({**payload, "run_in_background": True}).mode == "send"
        assert model.model_validate({**payload, "mode": "run"}).mode == "execute"
        assert model.model_validate({**payload, "mode": "background"}).mode == "send"
        assert model.model_validate({**payload, "mode": "execute"}).mode == "execute"


def test_removed_dead_params_absent_from_schema() -> None:
    """The dead / duplicate fields are gone from the advertised param schemas.

    ``pwsh`` used to advertise ``description`` (never read anywhere),
    ``sandbox_permissions`` / ``justification`` (never read by the shell tool)
    and ``run_in_background`` (a pure alias of ``mode='send'``); python used to
    advertise the same ``run_in_background`` alias.  ``mode`` is the single
    declared switch; the legacy booleans stay accepted as input shapes only.
    """
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
    from kimi_cli.tools.py import Params as PyParams

    gone = ("description", "sandbox_permissions", "justification", "run_in_background")
    for model in (PowershellParams, PyParams):
        props = model.model_json_schema()["properties"]
        for field in gone:
            assert field not in props, f"{model.__name__} still advertises {field}"
            assert field not in model.model_fields, f"{model.__name__} still declares {field}"
    # Legacy boolean input still normalizes to the canonical mode.
    assert PowershellParams(command="x", run_in_background=True).mode == "send"
    assert PyParams(code="x", run_in_background=True).mode == "send"


def test_other_tools_dead_params_removed_from_schema() -> None:
    """Round-2 cleanup: dead / deprecated fields are no longer advertised.

    * ``read_image.quality`` — declared 1..100 but never read (the compressor keeps
      its own fixed JPEG quality ladder).
    * ``write`` / ``edit`` ``sandbox_permissions`` — never read; the tools have no
      sandbox-widening code path.
    * ``list_agents.scope`` — both accepted values returned the same list.
    * ``job_output.kill`` — boolean alias of ``action='kill'``.
    """
    from kimi_cli.tools.background import TaskOutputParams
    from kimi_cli.tools.file.edit.params import EditParams
    from kimi_cli.tools.file.read_media import Params as ReadMediaParams
    from kimi_cli.tools.file.write import Params as WriteParams
    from kimi_cli.tools.subagent import AgentListParams

    removed = {
        ReadMediaParams: ("quality",),
        WriteParams: ("sandbox_permissions",),
        EditParams: ("sandbox_permissions",),
        AgentListParams: ("scope",),
        TaskOutputParams: ("kill",),
    }
    for model, gone in removed.items():
        props = model.model_json_schema()["properties"]
        for field in gone:
            assert field not in props, f"{model.__name__} still advertises {field}"
            assert field not in model.model_fields, f"{model.__name__} still declares {field}"

    # `EditParams.resolved_mode` is internal computed state: still a declared
    # field (validators set it, `_call_core` repairs it) but hidden from the
    # advertised schema via `SkipJsonSchema`.
    assert "resolved_mode" not in EditParams.model_json_schema()["properties"]
    assert "resolved_mode" in EditParams.model_fields

    # The two deprecated duplicates still normalise to their canonical field.
    assert TaskOutputParams(kill=True).action == "stop"
    assert TaskOutputParams(kill=True, action="get").action == "stop"


def test_pwsh_legacy_timeout_ms_converts_to_seconds() -> None:
    """Legacy ``timeoutMs`` (milliseconds) converts to canonical ``timeout`` seconds."""
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams

    assert PowershellParams(cmd="echo hi", timeoutMs=30000).timeout == 30
    # Canonical `timeout` wins when both spellings are supplied.
    assert PowershellParams(cmd="echo hi", timeout=5, timeoutMs=30000).timeout == 5
    # Legacy values round UP (ceil) to whole seconds and clamp to [1, 1200].
    assert PowershellParams(cmd="echo hi", timeoutMs=500).timeout == 1
    assert PowershellParams(cmd="echo hi", timeoutMs=1500).timeout == 2
    assert PowershellParams(cmd="echo hi", timeoutMs=10_000_000).timeout == 1200
    assert PowershellParams(cmd="echo hi", timeoutMs=0).timeout == 1


def test_shell_cmd_required_validator_shared() -> None:
    """Bash/Powershell share the input-required after-validator semantics."""
    from kimi_cli.tools.file.bash.bash_tool import BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams

    for model in (BashParams, PowershellParams):
        # Missing `command` fails Pydantic's required check on the wire key.
        with pytest.raises(ValidationError) as exc_info:
            model.model_validate({"mode": "execute"})
        assert any("command" in str(err["loc"]) for err in exc_info.value.errors())
        # Empty string passes required check and hits _validate_cmd, which
        # always names the wire key `command` (never Python field `cmd`).
        with pytest.raises(ValidationError, match=r"command cannot be empty when mode='execute'"):
            model.model_validate({"mode": "execute", "command": ""})
        with pytest.raises(ValidationError, match=r"command cannot be empty when continuing"):
            model.model_validate({"mode": "send", "task_id": "abc", "command": ""})
        # interactive mode allows command=""
        assert model.model_validate({"mode": "interactive", "command": ""}).mode == "interactive"
        ok = model.model_validate({"mode": "send", "task_id": "abc", "command": "echo hi"})
        assert ok.task_id == "abc"
        assert ok.mode == "send"
        # Bash also accepts `cmd` via populate_by_name and maps workdir/cwd.
    assert BashParams.model_validate({"cmd": "x", "workdir": "/tmp"}).cmd == "x"
    assert BashParams.model_validate({"cmd": "x", "workdir": "/tmp"}).cwd == "/tmp"


def test_python_params_still_validate_source() -> None:
    """Python keeps its own (looser) input rules; sanity-check unchanged."""
    from kimi_cli.tools.py import Params as PyParams

    with pytest.raises(ValidationError, match="code"):
        PyParams.model_validate({})
    # interactive without code is allowed for Python
    ok = PyParams.model_validate({"mode": "interactive"})
    assert ok.mode == "interactive"
    with pytest.raises(ValidationError, match="code cannot be empty when continuing"):
        PyParams.model_validate({"mode": "send", "task_id": "abc"})


def test_timeout_cap_shared_by_all_long_running_tools() -> None:
    """bash / pwsh / python / Run advertise one cap (1200s).

    ``MAX_TIMEOUT_SECONDS`` in ``prompt_common`` is the single source of truth
    for the *process-spawning* tools' 1200s ceiling: ``timeout_field()`` (python, Run)
    and the shell-specific ``Field``s of bash/pwsh (default 120, cap 1200) share
    that ceiling. ``job_output`` documents its own (longer) cap,
    ``background.MAX_JOB_OUTPUT_TIMEOUT_SECONDS``, which is pinned here as well.
    """
    from kimi_cli.tools.background import MAX_JOB_OUTPUT_TIMEOUT_SECONDS, TaskOutputParams
    from kimi_cli.tools.file.bash.bash_tool import BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
    from kimi_cli.tools.file.run import RunParams
    from kimi_cli.tools.prompt_common import MAX_TIMEOUT_SECONDS, timeout_field
    from kimi_cli.tools.py import Params as PyParams

    assert MAX_TIMEOUT_SECONDS == 1200
    # The shared factory itself carries the cap.
    class _TimeoutProbe(BaseModel):
        timeout: int = timeout_field()

    probe = _TimeoutProbe.model_json_schema()["properties"]["timeout"]
    assert probe["default"] == 30
    assert (probe["minimum"], probe["maximum"]) == (1, MAX_TIMEOUT_SECONDS)
    # PR-E shell timeout default is 120; shared timeout_field() stays default 30.
    assert BashParams.model_json_schema()["properties"]["timeout"]["default"] == 120
    assert PowershellParams.model_json_schema()["properties"]["timeout"]["default"] == 120
    assert PyParams.model_json_schema()["properties"]["timeout"]["default"] == 30
    assert RunParams.model_json_schema()["properties"]["timeout"]["default"] == 30
    models = (BashParams, PowershellParams, PyParams, RunParams)
    for model in models:
        prop = model.model_json_schema()["properties"]["timeout"]
        assert prop["minimum"] == 1, model.__name__
        assert prop["maximum"] == MAX_TIMEOUT_SECONDS, model.__name__
    # job_output observes an already-running task, so it carries its own cap.
    observe_prop = TaskOutputParams.model_json_schema()["properties"]["timeout"]
    assert observe_prop["minimum"] == 1
    assert observe_prop["maximum"] == MAX_JOB_OUTPUT_TIMEOUT_SECONDS
    assert MAX_JOB_OUTPUT_TIMEOUT_SECONDS > MAX_TIMEOUT_SECONDS
    # Boundary behaviour matches the advertised range for every tool.
    payloads: list[tuple[type, dict[str, Any]]] = [
        (BashParams, {"cmd": "x"}),
        (PowershellParams, {"cmd": "x"}),
        (PyParams, {"code": "x"}),
        (RunParams, {"command": "x"}),
        (TaskOutputParams, {}),
    ]
    for model, payload in payloads:
        cap = MAX_TIMEOUT_SECONDS if model is not TaskOutputParams else (
            MAX_JOB_OUTPUT_TIMEOUT_SECONDS
        )
        assert model.model_validate({**payload, "timeout": cap}).timeout == cap
        with pytest.raises(ValidationError):
            model.model_validate({**payload, "timeout": cap + 1})

def test_no_rtk_switch_in_shell_tool_params() -> None:
    """rtk is not a tool parameter; the shell tools expose no rtk toggle.

    Bash/pwsh auto-rewriting is gated by ``shell.rtk_rewrite`` in session config
    (default false), and the Python tool never rewrites with rtk — so none of
    the three param models should advertise an rtk field.
    """
    from kimi_cli.tools.file.bash.bash_tool import BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
    from kimi_cli.tools.py import Params as PyParams

    for model in (BashParams, PowershellParams, PyParams):
        assert not any("rtk" in name.lower() for name in model.model_fields), model.__name__
        prop_names = model.model_json_schema()["properties"]
        assert not any("rtk" in name.lower() for name in prop_names), model.__name__


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
