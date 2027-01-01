"""Phase 1 (PR-A) tool contract foundation & wire output unification tests.

Covers:
- `load_agent` passing `runtime` into `KimiToolset(runtime=runtime)`;
- `_base` static description snapshots with no dynamic PID;
- clean-text toolset hygiene (`_CLEAN_TEXT_TOOLS`, surrogate-only cleanup, no micro_compress);
- `self_bounded` bypass of secondary head+tail folding;
- fallback cut notes (clean read/grep path note, `Exit code:` last-line safety, gated `recall` marker);
- deferred `skill` tool read-hint catalog rendering (`format_skills_for_prompt` and runtime loader).
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import orjson
import pytest
from kaos.path import KaosPath
from pydantic import BaseModel, Field
from unittest import mock

from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue

from kimi_cli.skill import Skill, format_skills_for_prompt
from kimi_cli.soul.agent import Runtime, load_agent
from kimi_cli.soul.message import tool_result_to_message
from kimi_cli.soul.toolset import (
    KimiToolset,
    OversizedOutputDump,
    _strip_invalid_surrogates,
)
from kimi_cli.soul.verification_classifier import extract_exit_code, is_result_error
from kimi_cli.wire.types import TextPart, ToolCall, ToolResult

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKER_MANIFEST = REPO_ROOT / "src" / "kimix" / "agent_worker.json"


class _TextParams(BaseModel):
    text: str = ""


class _NamedTextTool(CallableTool2[_TextParams]):
    name: str = "stub"
    description: str = "Test stub tool."
    params: type[_TextParams] = _TextParams
    first_class: ClassVar[bool] = True
    brief_description: ClassVar[str] = "Stub tool brief."

    def __init__(self, name: str, output: str | list[Any] = "", message: str = "", is_error: bool = False, extras: dict[str, Any] | None = None):
        super().__init__(name=name, description=f"{name} description")
        self._out = output
        self._msg = message
        self._is_error = is_error
        self._extras = extras

    async def __call__(self, params: _TextParams) -> ToolReturnValue:
        rv: ToolReturnValue
        if self._is_error:
            rv = ToolError(message=self._msg, brief=self._msg, output=self._out)
        else:
            rv = ToolOk(output=self._out, message=self._msg, brief="ok")
        if self._extras is not None:
            rv.extras = self._extras
        return rv


async def _handle(ts: KimiToolset, name: str, args: dict[str, Any] | None = None) -> ToolResult:
    tc = ToolCall(
        id=f"tc-{name}-{os.urandom(2).hex()}",
        function=ToolCall.FunctionBody(name=name, arguments=orjson.dumps(args or {}).decode("utf-8")),
    )
    res = ts.handle(tc)
    if isinstance(res, asyncio.Task):
        return await res
    return res


# ── 1. KimiToolset(runtime=runtime) wiring in load_agent ─────────────────────


@pytest.mark.asyncio
async def test_load_agent_wires_runtime_into_kimi_toolset(runtime: Runtime) -> None:
    agent = await load_agent(WORKER_MANIFEST, runtime, mcp_configs=[])
    ts = agent.toolset
    assert isinstance(ts, KimiToolset)
    assert ts._runtime is runtime
    # Ceiling from loop_control is now reachable through runtime.config.
    ceiling = runtime.config.loop_control.tool_output_max_bytes
    if ceiling:
        assert ts._tool_output_byte_ceiling() == ceiling


# ── 2. `_base` snapshot & static description (no dynamic PID) ────────────────


def test_bash_and_pwsh_base_snapshot_matches_description_without_pid() -> None:
    from kimi_cli.tools.file.bash import bash_tool as bt
    from kimi_cli.tools.file.bash import pwsh_tool as pt
    from kimi_cli.tools.file.bash.bash_tool import Bash
    from kimi_cli.tools.file.bash.pwsh_tool import Powershell

    session = SimpleNamespace(
        custom_config={"config_json": {}},
        custom_data={},
    )
    with mock.patch.object(bt.sys, "platform", "win32"), mock.patch.object(
        bt, "_should_enable_bash", return_value=True
    ), mock.patch.object(bt, "find_bash", return_value=r"C:\Git\bin\bash.exe"):
        bash = Bash(session)
    with mock.patch.object(pt.sys, "platform", "win32"), mock.patch.object(
        pt, "find_pwsh", return_value=r"C:\pwsh\pwsh.exe"
    ):
        pwsh = Powershell(session)

    for tool in (bash, pwsh):
        assert tool.base.description == tool.description
        assert f"PID {os.getpid()}" not in tool.base.description
        assert "(PID " not in tool.base.description
        assert "$env:DSH" not in tool.base.description
        assert "[sandbox:" not in tool.base.description
        assert "[exit code:" not in tool.base.description

    # PR-E S-A slim shell descriptions and 3-parameter schemas.
    assert bash.base.description.startswith("Execute a command in Git Bash")
    assert "workdir" in bash.base.description
    assert len(bash.base.description) == 510
    assert pwsh.base.description.startswith("Execute a PowerShell command")
    assert "workdir" in pwsh.base.description
    assert len(pwsh.base.description) == 493
    for tool in (bash, pwsh):
        assert set(tool.base.parameters["properties"]) == {"command", "workdir", "timeout"}


@pytest.mark.asyncio
async def test_worker_first_class_tools_base_description_matches_instance(
    runtime: Runtime,
) -> None:
    agent = await load_agent(WORKER_MANIFEST, runtime, mcp_configs=[])
    for tool in agent.toolset.sorted_tools:
        instance = agent.toolset.find(tool.name)
        assert instance is not None
        assert tool.description == instance.description
        assert f"PID {os.getpid()}" not in tool.description


# ── 3. Clean-text toolset post-processing hygiene ────────────────────────────


def test_strip_invalid_surrogates_only_removes_surrogates() -> None:
    raw = "  " + "=" * 120 + "\u00a0\u3000e\u0301\u200d" + "\ud800\udfff" + "tail\n"
    cleaned = _strip_invalid_surrogates(raw)
    assert cleaned == "  " + "=" * 120 + "\u00a0\u3000e\u0301\u200d" + "tail\n"
    assert cleaned.count("=") == 120
    cleaned.encode("utf-8")  # encodable after surrogate removal


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", sorted(["read", "edit", "write", "grep", "bash", "pwsh"]))
async def test_clean_text_tools_skip_sanitize_and_micro_compress(tool_name: str) -> None:
    body = "  leading = " + "=" * 120 + "\u00a0\u3000e\u0301" + "\n\n\n" + ("z" * 4000) + "\n\n"
    ts = KimiToolset()
    ts.add(_NamedTextTool(tool_name, output=body))
    tr = await _handle(ts, tool_name, {"text": "x"})
    assert isinstance(tr.return_value.output, str)
    # Exact byte-for-byte preservation (no NFC, no NBSP→space, no blank-line merge).
    assert tr.return_value.output == body


@pytest.mark.asyncio
async def test_non_clean_tools_still_sanitize_repeats() -> None:
    body = "=" * 120 + "\n" + ("some log line\n" * 500)
    ts = KimiToolset()
    ts.add(_NamedTextTool("mcp_non_clean_stub", output=body))
    tr = await _handle(ts, "mcp_non_clean_stub", {"text": "x"})
    assert isinstance(tr.return_value.output, str)
    assert "=" * 120 not in tr.return_value.output


# ── 4. self_bounded & fallback cut notes ─────────────────────────────────────


@pytest.mark.asyncio
async def test_self_bounded_skips_secondary_toolset_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    body = "self-bounded line content\n" * 3000
    ts = KimiToolset()
    monkeypatch.setattr(ts, "_get_max_output_bytes", lambda: 2048)
    ts.add(_NamedTextTool("read", output=body, extras={"self_bounded": True}))
    tr = await _handle(ts, "read")
    assert tr.return_value.output == body
    assert tr.return_value.message == ""


@pytest.mark.asyncio
async def test_fallback_cut_note_clean_path_and_exit_code_last_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime = SimpleNamespace(
        llm=SimpleNamespace(max_context_size=1_000_000),
        config=SimpleNamespace(loop_control=SimpleNamespace(tool_output_max_bytes=0)),
        session=SimpleNamespace(dir=tmp_path / "sess", work_dir=tmp_path),
        read_only=False,
        subagent_type=None,
    )
    ts = KimiToolset(runtime=runtime)  # type: ignore[arg-type]
    monkeypatch.setattr(ts, "_get_max_output_bytes", lambda: 2048)
    monkeypatch.setattr(
        ts,
        "_dump_oversized_output_info",
        mock.AsyncMock(
            return_value=OversizedOutputDump(
                display_path=".kimix_cache/sess/tool_output/dump.txt",
                artifact_marker='[artifact: art_1 | recall(artifact_id="art_1")]',
            )
        ),
    )
    big_body = "stdout line\n" * 3000
    ts.add(_NamedTextTool("bash", output=big_body, message="Exit code: 2", is_error=True))

    # No `recall` registered: artifact marker must NOT be advertised, and
    # `Exit code: 2` stays the final line after message conversion.
    tr = await _handle(ts, "bash")
    assert tr.return_value.message == "Exit code: 2"
    msg = tool_result_to_message(tr)
    text = msg.extract_text("\n")
    cut_note = (
        "[Output truncated; full output saved to .kimix_cache/sess/tool_output/dump.txt. "
        "Read that path with read (offset/limit) or grep to inspect the rest.]"
    )
    assert cut_note in text
    assert "recall(" not in text
    assert text.splitlines()[-1] == "Exit code: 2"
    assert len(msg.content) == 1
    assert is_result_error(msg) is True
    assert extract_exit_code(text) == 2

    # Non-Exit-code fallback message also uses the clean cut note.
    ts2 = KimiToolset(runtime=runtime)  # type: ignore[arg-type]
    monkeypatch.setattr(ts2, "_get_max_output_bytes", lambda: 2048)
    monkeypatch.setattr(
        ts2,
        "_dump_oversized_output_info",
        mock.AsyncMock(
            return_value=OversizedOutputDump(
                display_path="rel/out.txt", artifact_marker='recall(artifact_id="a")'
            )
        ),
    )
    ts2.add(_NamedTextTool("mcp_big_stub", output=big_body, message="saved note"))
    tr2 = await _handle(ts2, "mcp_big_stub")
    assert "full output saved to rel/out.txt" in tr2.return_value.message
    assert "recall(" not in tr2.return_value.message
    assert "recall(" not in tool_result_to_message(tr2).extract_text("\n")

    # With a callable (first-class) recall tool, artifact marker IS allowed.
    ts2.add(_NamedTextTool("recall", output="recall stub"))
    tr3 = await _handle(ts2, "mcp_big_stub", {"text": "distinct-arg"})
    assert "recall(" in tr3.return_value.message

    # Fallback inline text (no display_path) is preserved.
    ts3 = KimiToolset()
    monkeypatch.setattr(ts3, "_get_max_output_bytes", lambda: 2048)
    monkeypatch.setattr(
        ts3,
        "_dump_oversized_output_info",
        mock.AsyncMock(return_value=OversizedOutputDump(display_path=None, artifact_marker="")),
    )
    ts3.add(_NamedTextTool("mcp_inline_stub", output=big_body))
    tr4 = await _handle(ts3, "mcp_inline_stub")
    assert "returned a head+tail preview inline." in tr4.return_value.message


# ── 5. `tool_search` exact_name full schema (no 200-char description cut) ────


@pytest.mark.asyncio
async def test_tool_search_exact_name_keeps_long_descriptions_and_strips_titles() -> None:
    from kimi_cli.tools.tool_search import _trim_schema

    long_desc = "Detailed constraint sentence. " * 30  # > 500 chars
    schema = {
        "title": "Params",
        "$defs": {"Unused": {"type": "string"}},
        "type": "object",
        "properties": {
            "query": {
                "title": "Query",
                "type": "string",
                "description": long_desc,
            }
        },
        "required": ["query"],
    }
    trimmed = _trim_schema(schema, max_desc=None, drop_metadata=True)
    assert "title" not in trimmed and "$defs" not in trimmed
    assert "title" not in trimmed["properties"]["query"]
    assert trimmed["properties"]["query"]["description"] == long_desc

    # End-to-end through a deferred second-class tool with a long field description.
    class _LongParams(BaseModel):
        query: str = Field(description=long_desc)

    class _LongTool(CallableTool2[_LongParams]):
        name: str = "long_desc_tool"
        brief_description: ClassVar[str] = "Long description tool."
        description: str = "Long description tool full text."
        params: type[_LongParams] = _LongParams
        first_class: ClassVar[bool] = False

        async def __call__(self, params: _LongParams) -> ToolReturnValue:
            return ToolOk(output=params.query)

    ts = KimiToolset()
    ts.add(_LongTool())
    assert "long_desc_tool" not in {t.name for t in ts.tools}

    # Query lists it without unlocking or leaking schema.
    q = await _handle(ts, "tool_search", {"query": "long_desc_tool"})
    qdata = orjson.loads(q.return_value.output)
    assert "parameters" not in qdata["tools"][0]
    assert ts.is_activated("long_desc_tool") is False

    exact = await _handle(ts, "tool_search", {"exact_name": "long_desc_tool"})
    edata = orjson.loads(exact.return_value.output)
    prop = edata["tools"][0]["parameters"]["properties"]["query"]
    assert prop["description"] == long_desc
    assert "title" not in prop
    assert ts.is_activated("long_desc_tool") is True


# ── 6. Deferred `skill` hint in skill catalog ────────────────────────────────


def _make_skill(name: str, tmp_path: Path) -> Skill:
    skill_dir = tmp_path / name
    skill_md = skill_dir / "SKILL.md"
    return Skill(
        name=name,
        description=f"Description for {name}",
        dir=KaosPath.unsafe_from_local_path(skill_dir),
        skill_md_file=KaosPath.unsafe_from_local_path(skill_md),
        scope="project",
    )


def test_format_skills_for_prompt_deferred_flag_backward_compatible(tmp_path: Path) -> None:
    skills = [_make_skill("alpha", tmp_path)]
    default_render = format_skills_for_prompt(skills)
    assert "Use the `skill` tool" in default_render
    assert "Path:" not in default_render

    deferred_render = format_skills_for_prompt(skills, skill_tool_deferred=True)
    assert "Use the `skill` tool" not in deferred_render
    assert str(skills[0].skill_md_file) in deferred_render
    assert "`read`" in deferred_render
    assert "Path:" in deferred_render

    # Name-only overflow entries also keep their SKILL.md paths and never tell
    # the model to call `skill(name="")` while `skill` is locked.
    many = [_make_skill(f"skill_{i:03d}", tmp_path) for i in range(60)]
    tight = format_skills_for_prompt(
        many, max_budget_tokens=200, skill_tool_deferred=True
    )
    assert "call `skill(name=" not in tight
    assert "`read`" in tight
    if "Additional (name-only)" in tight:
        pytest.fail("deferred catalog should not emit path-less name-only buckets")
    assert "Path:" in tight or ".md" in tight


@pytest.mark.asyncio
async def test_load_agent_deferred_skill_catalog_uses_read_paths(
    runtime: Runtime, tmp_path: Path
) -> None:
    skill = _make_skill("alpha", tmp_path)
    runtime.skills = {"alpha": skill}
    agent = await load_agent(
        WORKER_MANIFEST,
        runtime,
        mcp_configs=[],
        custom_system_prompt=lambda rt, is_compacting=False: rt.builtin_args.KIMI_SKILLS,
    )
    assert isinstance(agent.toolset, KimiToolset)
    assert agent.toolset.is_second_class("skill") is True
    assert runtime.skill_tool_deferred is True
    prompt = agent.get_system_prompt()
    assert str(skill.skill_md_file) in prompt
    assert "`read`" in prompt
    assert "Use the `skill` tool" not in prompt

    # A manifest that keeps `skill` first-class keeps the skill-tool hint.
    from kimi_cli.agentspec import DEFAULT_AGENT_FILE

    default_agent = await load_agent(
        DEFAULT_AGENT_FILE,
        runtime,
        mcp_configs=[],
        start_mcp_loading=False,
        custom_system_prompt=lambda rt, is_compacting=False: rt.builtin_args.KIMI_SKILLS,
    )
    if not default_agent.toolset.is_second_class("skill"):
        catalog = default_agent.runtime.builtin_args.KIMI_SKILLS
        assert "Use the `skill` tool" in catalog
