"""Stage-2 regression tests for ``kimix-defection.md`` (D-1..D-5, §4.1–§4.5).

Covers:
* D-1 / §4.1 — non-interactive worker soft ceilings (24K prune / 50K compaction)
  bound a 1M-token window far below the 700K/800K ratio triggers; optional
  ``compaction_large_window_cap`` caps only windows > 128K; explicit ``0``
  overrides in ``loop_control`` still disable soft thresholds.
* D-2 / §4.2 — worker ``tool_output_max_bytes == 32_768`` is enforced on a 1M
  window by ``KimiToolset``: oversized (> 32 KiB) outputs are folded to a bounded
  head/tail preview + archive pointer (never returned verbatim), including
  ``self_bounded`` read-style outputs of 32–50 KiB.
* D-3 / §4.3 — worker ``deferred_catalog_extensions_only`` omits
  ``<deferred-tools-catalog>`` when only builtin second-class tools exist while
  keeping them discoverable by name in ``tool_search``'s description (full
  description/schema never leak before ``tool_search``), still rendering the
  catalog when MCP/plugin extension tools are deferred;
  ``skill_catalog_include_builtin=False`` omits builtin skills while keeping
  project/user/extra skills (and avoids empty ``Skills:`` wrappers).
* D-4 / §4.4 — ``KimiSoul.__init__`` wires ``prune_elide_thinking`` and
  ``prune_dedupe_near_duplicates`` into ``ContextPruner``; ``_cache_depth_floor``
  unlocks the middle band above ``prune_soft_token_threshold`` while honoring an
  explicit ``prune_min_cache_prefix_depth``; a 12-request simulation on a 1M
  window using ``KimiSoul``'s real ``_pruner`` + ``_cache_depth_floor`` + worker
  soft-prune defaults elides old reasoning, fires far below ``context_usage=0.1``
  and dramatically reduces cumulative replayed prompt tokens.
* D-5 / §4.5 — worker defaults enable the advisory ``convergence_gate_enabled``
  (interactive default stays ``False``) and the worker prompt carries the
  soft-ceiling wrap-up clause.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import orjson
import pytest
from kaos.path import KaosPath
from pydantic import BaseModel, Field

from kimi_cli.config import LoopControl
from kimi_cli.llm import LLM
from kimi_cli.skill import Skill
from kimi_cli.soul.agent import Agent, Runtime, render_skill_catalog_for_runtime
from kimi_cli.soul.compaction import should_auto_compact
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_budget import (
    LARGE_WINDOW_CUTOFF_TOKENS,
    compaction_threshold,
)
from kimi_cli.soul.context_pruning import _THINK_ELISION_MARKER, ContextPruner
from kimi_cli.soul.kimisoul import KimiSoul
from kimi_cli.soul.tool_pairing import validate_tool_call_pairing
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.utils.tokens import count_message_tokens
from kimi_cli.wire.types import TextPart, ThinkPart, ToolCall, ToolResult
from kimix.utils.config import (
    _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD,
    _WORKER_COST_DEFAULTS,
    _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD,
    _WORKER_TASK_TOKEN_BUDGET,
    _WORKER_TOOL_OUTPUT_MAX_BYTES,
    _apply_worker_cost_defaults,
    _create_config,
)
from kosong.message import Message, ToolCall as KosongToolCall
from kosong.tooling import CallableTool2, ToolOk, ToolReturnValue


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _worker_loop_control(**overrides: Any) -> LoopControl:
    lc = LoopControl(non_interactive=True)
    _apply_worker_cost_defaults(lc, {})
    for key, value in overrides.items():
        setattr(lc, key, value)
    return lc


class _TextParams(BaseModel):
    text: str = ""


class _OutputTool(CallableTool2[_TextParams]):
    name: str = "stub_output"
    description: str = "Returns a canned output payload."
    params: type[_TextParams] = _TextParams
    first_class: ClassVar[bool] = True
    brief_description: ClassVar[str] = "Return canned output."

    def __init__(self, name: str, output: str, *, self_bounded: bool = False) -> None:
        super().__init__(name=name, description=f"{name} description")
        self._out = output
        self._self_bounded = self_bounded

    async def __call__(self, params: _TextParams) -> ToolReturnValue:
        rv = ToolOk(output=self._out, message="", brief="ok")
        if self._self_bounded:
            rv.extras = {**(rv.extras or {}), "self_bounded": True}
        return rv


class _SecretParams(BaseModel):
    secret_schema_field_xyz: str = Field(
        default="", description="SECRET_SCHEMA_PARAM_DESCRIPTION"
    )


class _SecondClassSecretTool(CallableTool2[_SecretParams]):
    name: str = "alpha_research"
    description: str = (
        "FULL_SECRET_DESCRIPTION_ALPHA: elaborate multi-paragraph instructions "
        "that must never reach the model before tool_search unlocks it."
    )
    params: type[_SecretParams] = _SecretParams
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Research internal topics on demand."

    async def __call__(self, params: _SecretParams) -> ToolReturnValue:
        return ToolOk(output="secret result", message="", brief="done")


class _PluginEchoTool(CallableTool2[_TextParams]):
    name: str = "plugin_ext_echo"
    description: str = "Extension plugin echo tool."
    params: type[_TextParams] = _TextParams
    first_class: ClassVar[bool] = True
    brief_description: ClassVar[str] = "Echo via plugin extension."

    async def __call__(self, params: _TextParams) -> ToolReturnValue:
        return ToolOk(output=params.text, message="", brief="ok")


_HANDLE_SEQ = 0


async def _handle(ts: KimiToolset, name: str, args: dict[str, Any] | None = None) -> ToolResult:
    global _HANDLE_SEQ
    _HANDLE_SEQ += 1
    tc = ToolCall(
        id=f"tc-{_HANDLE_SEQ}-{name}",
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(args or {}).decode("utf-8")
        ),
    )
    res = ts.handle(tc)
    if isinstance(res, asyncio.Task):
        return await res
    return res


def _make_skill(name: str, scope: str) -> Skill:
    base = KaosPath(f"C:/skills/{scope}/{name}")
    return Skill(
        name=name,
        description=f"Description for {name}",
        dir=base,
        skill_md_file=base / "SKILL.md",
        scope=scope,  # type: ignore[arg-type]
    )


def _skill_runtime(lc: Any, skills: dict[str, Skill]) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(loop_control=lc),
        llm=SimpleNamespace(max_context_size=1_000_000),
        skill_usage_store=None,
        skill_tool_deferred=False,
        skills=skills,
    )


def _soul_for_live_prompt(
    toolset: KimiToolset,
    *,
    deferred_catalog_extensions_only: bool | None = None,
) -> KimiSoul:
    soul = object.__new__(KimiSoul)
    soul._agent = SimpleNamespace(  # type: ignore[attr-defined]
        get_system_prompt=lambda: "Worker system prompt.\n\n<env>\nOS: Windows\n</env>",
        toolset=toolset,
    )
    lc_kwargs: dict[str, Any] = {
        "tool_search_catalog_max_tokens": 2_000,
        "repomem_session_snapshot_enabled": False,
    }
    if deferred_catalog_extensions_only is not None:
        lc_kwargs["deferred_catalog_extensions_only"] = deferred_catalog_extensions_only
    soul._loop_control = SimpleNamespace(**lc_kwargs)  # type: ignore[attr-defined]
    soul._repomem_session_snapshot_computed = True  # type: ignore[attr-defined]
    soul._repomem_session_snapshot = None  # type: ignore[attr-defined]
    return soul


# ---------------------------------------------------------------------------
# 1. D-1 & §4.1 — effective soft ceilings on 1M windows + large_window_cap
# ---------------------------------------------------------------------------


def test_d1_worker_defaults_bound_1m_compaction_threshold() -> None:
    assert _WORKER_PRUNE_SOFT_TOKEN_THRESHOLD == 24_000
    assert _WORKER_COMPACTION_SOFT_TOKEN_THRESHOLD == 50_000
    assert "task_token_budget" not in _WORKER_COST_DEFAULTS
    assert _WORKER_TASK_TOKEN_BUDGET == 1_000_000

    lc = _worker_loop_control()
    assert lc.compaction_soft_token_threshold == 50_000
    assert lc.prune_soft_token_threshold == 24_000
    assert lc.compaction_large_window_cap == 0

    common = {
        "trigger_ratio": lc.compaction_trigger_ratio,
        "reserved_context_size": lc.reserved_context_size,
    }
    # 1M window without soft threshold would compact at 800K — never reached by
    # benchmark tasks peaking at ~126K tokens.
    assert compaction_threshold(1_000_000, soft_token_threshold=0, **common) == 800_000
    threshold = compaction_threshold(
        1_000_000,
        soft_token_threshold=lc.compaction_soft_token_threshold,
        **common,
    )
    assert threshold == 50_000
    assert threshold != 800_000

    assert (
        should_auto_compact(
            50_000,
            1_000_000,
            soft_token_threshold=lc.compaction_soft_token_threshold,
            **common,
        )
        is True
    )
    assert (
        should_auto_compact(
            49_999,
            1_000_000,
            soft_token_threshold=lc.compaction_soft_token_threshold,
            **common,
        )
        is False
    )

    # KimiSoul._compaction_threshold also honors worker defaults.
    soul = object.__new__(KimiSoul)
    soul._loop_control = lc  # type: ignore[attr-defined]
    soul._runtime = SimpleNamespace(  # type: ignore[attr-defined]
        llm=SimpleNamespace(
            max_context_size=1_000_000,
            chat_provider=SimpleNamespace(
                model_name="fake-model", _generation_kwargs={"max_tokens": 32_000}
            ),
        ),
        config=SimpleNamespace(max_tokens=32_000),
    )
    assert soul._compaction_threshold() == 50_000


def test_d1_large_window_cap_applies_only_above_128k_and_forwards() -> None:
    assert LARGE_WINDOW_CUTOFF_TOKENS == 128_000
    # Soft threshold disabled, large_window_cap=64_000 caps 1M window to 64K.
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=0.8,
            reserved_context_size=75_000,
            max_tokens=16_384,
            soft_token_threshold=0,
            large_window_cap=64_000,
        )
        == 64_000
    )
    assert should_auto_compact(
        64_000,
        1_000_000,
        trigger_ratio=0.8,
        reserved_context_size=75_000,
        max_tokens=16_384,
        soft_token_threshold=0,
        large_window_cap=64_000,
    )
    assert not should_auto_compact(
        63_999,
        1_000_000,
        trigger_ratio=0.8,
        reserved_context_size=75_000,
        max_tokens=16_384,
        soft_token_threshold=0,
        large_window_cap=64_000,
    )

    # 128K window is NOT affected by large_window_cap: still min(128K*0.8, W-reserve).
    uncapped_128k = compaction_threshold(
        128_000,
        trigger_ratio=0.8,
        reserved_context_size=10_000,
        max_tokens=16_384,
        soft_token_threshold=0,
    )
    capped_128k = compaction_threshold(
        128_000,
        trigger_ratio=0.8,
        reserved_context_size=10_000,
        max_tokens=16_384,
        soft_token_threshold=0,
        large_window_cap=64_000,
    )
    # Reserve = max(output budget 16,384 + margin 4,096, policy floor 10,000,
    # free-space floor 6,400) = 20,480, so window - reserve = 107,520 > 102,400.
    assert uncapped_128k == min(int(128_000 * 0.8), 128_000 - 20_480) == 102_400
    assert capped_128k == uncapped_128k == 102_400

    # Both soft and large_window_cap compose with min() on large windows.
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=0.8,
            reserved_context_size=75_000,
            soft_token_threshold=50_000,
            large_window_cap=40_000,
        )
        == 40_000
    )
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=0.8,
            reserved_context_size=75_000,
            soft_token_threshold=50_000,
            large_window_cap=0,
        )
        == 50_000
    )

    # KimiSoul._compaction_threshold forwards compaction_large_window_cap.
    soul = object.__new__(KimiSoul)
    soul._loop_control = LoopControl(  # type: ignore[attr-defined]
        compaction_soft_token_threshold=0,
        compaction_large_window_cap=64_000,
    )
    soul._runtime = SimpleNamespace(  # type: ignore[attr-defined]
        llm=SimpleNamespace(
            max_context_size=1_000_000,
            chat_provider=SimpleNamespace(
                model_name="fake-model", _generation_kwargs={"max_tokens": 16_384}
            ),
        ),
        config=SimpleNamespace(max_tokens=16_384),
    )
    assert soul._compaction_threshold() == 64_000


def test_d1_explicit_zero_loop_control_override_disables_soft_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import kimix.base as base

    monkeypatch.setattr(base, "_default_non_interactive", True)
    monkeypatch.setattr(base, "_default_thinking_effort", None, raising=False)
    monkeypatch.setattr(base, "_default_adaptive_reasoning", None, raising=False)
    monkeypatch.setattr(base, "_default_token_budget", None, raising=False)
    monkeypatch.delenv("KIMIX_NON_INTERACTIVE", raising=False)

    cfg, _ = _create_config(
        {
            "type": "openai_legacy",
            "url": "http://127.0.0.1:1/v1",
            "model": "round3-test",
            "api_key": "sk-test",
            "max_context_size": 1_000_000,
            "loop_control": {
                "non_interactive": True,
                "compaction_soft_token_threshold": 0,
                "prune_soft_token_threshold": 0,
            },
        }
    )
    lc = cfg.loop_control
    assert lc.non_interactive is True
    assert lc.compaction_soft_token_threshold == 0
    assert lc.prune_soft_token_threshold == 0
    # Explicit 0 restores pure window-ratio behavior on 1M windows (800K).
    assert (
        compaction_threshold(
            1_000_000,
            trigger_ratio=lc.compaction_trigger_ratio,
            reserved_context_size=lc.reserved_context_size,
            soft_token_threshold=lc.compaction_soft_token_threshold,
            large_window_cap=lc.compaction_large_window_cap,
        )
        == 800_000
    )
    # Other worker cost defaults are still applied when not explicitly pinned.
    assert lc.tool_output_max_bytes == 32_768
    assert lc.deferred_catalog_extensions_only is True
    assert lc.skill_catalog_include_builtin is False


# ---------------------------------------------------------------------------
# 2. D-2 & §4.2 — 32 KiB tool output ceiling enforced on a 1M window
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d2_worker_32kib_tool_output_ceiling_folds_oversized_outputs(
    tmp_path: Path,
) -> None:
    lc = _worker_loop_control()
    assert lc.tool_output_max_bytes == 32_768

    runtime = SimpleNamespace(
        llm=SimpleNamespace(max_context_size=1_000_000),
        config=SimpleNamespace(loop_control=lc),
        session=SimpleNamespace(dir=tmp_path / "sess", work_dir=tmp_path),
        read_only=False,
        subagent_type=None,
    )
    ts = KimiToolset(runtime=runtime)  # type: ignore[arg-type]
    assert ts._tool_output_byte_ceiling() == 32_768
    assert ts._get_max_output_bytes() == 32_768
    assert ts.estimate_tool_output_token_budget(1_000_000, 0) == 8_192

    # A 50 KiB output whose lines stay distinct (no repetition compression shortcut).
    big_50kib = "".join(
        f"L{i:05d} payload {i * 7919:08d} abcdefghijklmnopqrstuvwxyz\n" for i in range(1_300)
    )[: 50 * 1024]
    assert len(big_50kib.encode("utf-8")) == 51_200

    # 1) Regular (non-self_bounded) tool output > 32 KiB is folded + archived.
    ts.add(_OutputTool("custom_dump", big_50kib), source="builtin")
    # 2) ``self_bounded`` read-style tool output in (32 KiB, 50 KiB] also respects
    #    the explicit worker ceiling (D-2: 37,264-byte read result in real2).
    read_like_40kib = big_50kib[: 40 * 1024]
    ts.add(_OutputTool("read", read_like_40kib, self_bounded=True), source="builtin")
    # 3) A full 50 KiB ``self_bounded`` output must not bypass the 32 KiB ceiling.
    ts.add(_OutputTool("grep", big_50kib, self_bounded=True), source="builtin")

    for tool_name in ("custom_dump", "read", "grep"):
        tr = await _handle(ts, tool_name)
        out = tr.return_value.output
        assert isinstance(out, str)
        out_bytes = len(out.encode("utf-8"))
        # Never returned verbatim above 32 KiB.
        assert out != (read_like_40kib if tool_name == "read" else big_50kib)
        assert out_bytes < 32_768
        combined = out + "\n" + (tr.return_value.message or "")
        assert len(combined.encode("utf-8")) <= 32_768
        assert "Output truncated" in combined

    # Full oversized outputs were archived on disk for on-demand retrieval.
    dump_dir = tmp_path / "sess" / "tool_output"
    dump_files = list(dump_dir.glob("*.txt"))
    assert len(dump_files) == 3
    archived_sizes = sorted(f.stat().st_size for f in dump_files)
    assert archived_sizes == [40 * 1024, 51_200, 51_200]

    # Interactive default (tool_output_max_bytes=0) keeps self_bounded exemption:
    # a 50 KiB self_bounded read output is NOT double-truncated by the toolset.
    interactive_runtime = SimpleNamespace(
        llm=SimpleNamespace(max_context_size=1_000_000),
        config=SimpleNamespace(loop_control=LoopControl()),
        session=SimpleNamespace(dir=tmp_path / "sess_i", work_dir=tmp_path),
        read_only=False,
        subagent_type=None,
    )
    ts_interactive = KimiToolset(runtime=interactive_runtime)  # type: ignore[arg-type]
    ts_interactive.add(_OutputTool("read", big_50kib, self_bounded=True), source="builtin")
    tr_i = await _handle(ts_interactive, "read")
    assert tr_i.return_value.output == big_50kib


# ---------------------------------------------------------------------------
# 3. D-3 & §4.3 — deferred catalog & skill catalog prompt overhead
# ---------------------------------------------------------------------------


def test_d3_deferred_catalog_extensions_only_hides_builtin_only_catalog() -> None:
    toolset = KimiToolset()
    toolset.add(_SecondClassSecretTool(), source="builtin")

    # Only builtin second-class tools deferred: extension set is empty.
    assert toolset.deferred_tools == frozenset({"alpha_research"})
    assert toolset.extension_deferred_tools == frozenset()

    soul = _soul_for_live_prompt(toolset, deferred_catalog_extensions_only=True)
    prompt = soul._build_live_system_prompt()

    # Catalog block omitted, and nothing secret leaks into the prompt.
    assert "<deferred-tools-catalog>" not in prompt
    assert "FULL_SECRET_DESCRIPTION_ALPHA" not in prompt
    assert "SECRET_SCHEMA_PARAM_DESCRIPTION" not in prompt
    assert "secret_schema_field_xyz" not in prompt

    # Inline tool list excludes the second-class tool, but includes tool_search
    # whose description still names the second-class tool.
    inline_tools = {t.name: t for t in toolset.sorted_tools}
    assert "alpha_research" not in inline_tools
    assert "tool_search" in inline_tools
    ts_schema = inline_tools["tool_search"]
    ts_dump = orjson.dumps(ts_schema.model_dump()).decode("utf-8")
    assert "alpha_research" in ts_schema.description
    assert "alpha_research" in ts_dump
    # Full description, brief summary and schema fields never leak via any surface.
    for leaked in (
        "FULL_SECRET_DESCRIPTION_ALPHA",
        "elaborate multi-paragraph",
        "Research internal topics on demand",
        "SECRET_SCHEMA_PARAM_DESCRIPTION",
        "secret_schema_field_xyz",
    ):
        assert leaked not in ts_dump, f"leaked {leaked!r} in tool_search schema"
        for t in toolset.sorted_tools:
            assert leaked not in orjson.dumps(t.model_dump()).decode("utf-8")

    # Direct call before tool_search is rejected without executing tool logic.
    # (Checked synchronously via the gate predicate.)
    assert toolset._second_class_rejection("alpha_research") is not None

    # Interactive default (deferred_catalog_extensions_only omitted / False)
    # still renders <deferred-tools-catalog> (backward compatible).
    soul_default = _soul_for_live_prompt(toolset, deferred_catalog_extensions_only=None)
    assert "<deferred-tools-catalog>" in soul_default._build_live_system_prompt()
    soul_false = _soul_for_live_prompt(toolset, deferred_catalog_extensions_only=False)
    assert "<deferred-tools-catalog>" in soul_false._build_live_system_prompt()

    # When MCP/plugin extension tools ARE deferred, catalog renders under worker flag.
    toolset.add(_PluginEchoTool(), source="plugin", server_name="plugin")
    assert toolset.apply_extension_deferral(force=True) is True
    assert toolset.extension_deferred_tools == frozenset({"plugin_ext_echo"})
    assert toolset.deferred_tools == frozenset({"alpha_research", "plugin_ext_echo"})

    prompt_ext = soul._build_live_system_prompt()
    assert "<deferred-tools-catalog>" in prompt_ext
    assert "plugin_ext_echo" in prompt_ext
    # Full schema of second-class builtin still never appears in the catalog.
    assert "FULL_SECRET_DESCRIPTION_ALPHA" not in prompt_ext
    assert "secret_schema_field_xyz" not in prompt_ext


def test_d3_skill_catalog_include_builtin_filtering() -> None:
    builtin_skill = _make_skill("builtin-alpha-skill", "builtin")
    project_skill = _make_skill("project-beta-skill", "project")
    user_skill = _make_skill("user-gamma-skill", "user")
    extra_skill = _make_skill("extra-delta-skill", "extra")
    skills = {
        "b": builtin_skill,
        "p": project_skill,
        "u": user_skill,
        "e": extra_skill,
    }

    # Interactive default includes builtin skills (unchanged).
    lc_interactive = LoopControl()
    assert lc_interactive.skill_catalog_include_builtin is True
    rendered_all = render_skill_catalog_for_runtime(_skill_runtime(lc_interactive, skills))  # type: ignore[arg-type]
    for name in (
        "builtin-alpha-skill",
        "project-beta-skill",
        "user-gamma-skill",
        "extra-delta-skill",
    ):
        assert name in rendered_all

    # Stub loop_control lacking the new attribute defaults to include_builtin=True.
    stub_lc = SimpleNamespace(
        skill_catalog_max_tokens=1_200,
        skill_catalog_max_ratio=0.02,
        skill_description_max_chars=120,
    )
    rendered_stub = render_skill_catalog_for_runtime(_skill_runtime(stub_lc, skills))  # type: ignore[arg-type]
    assert "builtin-alpha-skill" in rendered_stub

    # Worker defaults set skill_catalog_include_builtin=False.
    lc_worker = _worker_loop_control()
    assert lc_worker.skill_catalog_include_builtin is False
    rendered_worker = render_skill_catalog_for_runtime(_skill_runtime(lc_worker, skills))  # type: ignore[arg-type]
    assert "builtin-alpha-skill" not in rendered_worker
    assert "project-beta-skill" in rendered_worker
    assert "user-gamma-skill" in rendered_worker
    assert "extra-delta-skill" in rendered_worker

    # Only builtin skills + include_builtin=False -> empty string (no Skills: wrapper).
    only_builtin = {"b": builtin_skill}
    rendered_only_builtin = render_skill_catalog_for_runtime(  # type: ignore[arg-type]
        _skill_runtime(lc_worker, only_builtin)
    )
    assert rendered_only_builtin == ""
    assert "No skills found" not in rendered_only_builtin

    # Worker system prompt omits Skills: block entirely when KIMI_SKILLS is empty.
    from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

    prompt_fn = get_system_prompt(
        yolo=True, work_dir="C:/ws", agent_role=SystemPromptType.Worker
    )
    worker_prompt = prompt_fn(
        SimpleNamespace(
            config=SimpleNamespace(loop_control=lc_worker),
            builtin_args=SimpleNamespace(
                KIMI_OS="Windows",
                KIMI_WORK_DIR="C:/ws",
                KIMI_SKILLS=rendered_only_builtin,
            ),
        )
    )
    assert "Skills:" not in worker_prompt

    # Explicit skill_catalog_include_builtin=True override still wins for workers.
    lc_worker_override = _worker_loop_control(skill_catalog_include_builtin=True)
    rendered_override = render_skill_catalog_for_runtime(  # type: ignore[arg-type]
        _skill_runtime(lc_worker_override, only_builtin)
    )
    assert "builtin-alpha-skill" in rendered_override


# ---------------------------------------------------------------------------
# 4. D-4 & §4.4 — pruner flag wiring, cache-depth floor & 12-request simulation
# ---------------------------------------------------------------------------


def test_d4_kimisoul_init_wires_pruner_thinking_and_dedupe_flags(
    runtime: Runtime, tmp_path: Path
) -> None:
    runtime.config.loop_control.prune_elide_thinking = False
    runtime.config.loop_control.prune_dedupe_near_duplicates = False
    agent = Agent(
        name="Pruner Flags Agent",
        system_prompt="Test prompt.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    soul_off = KimiSoul(agent, context=Context(file_backend=tmp_path / "h_off.jsonl"))
    assert isinstance(soul_off._pruner, ContextPruner)
    assert soul_off._pruner._elide_thinking is False
    assert soul_off._pruner._dedupe_near_duplicates is False

    runtime.config.loop_control.prune_elide_thinking = True
    runtime.config.loop_control.prune_dedupe_near_duplicates = True
    soul_on = KimiSoul(agent, context=Context(file_backend=tmp_path / "h_on.jsonl"))
    assert soul_on._pruner._elide_thinking is True
    assert soul_on._pruner._dedupe_near_duplicates is True


def test_d4_cache_depth_floor_unlocks_middle_band_and_honors_explicit() -> None:
    soul = object.__new__(KimiSoul)
    soul._loop_control = LoopControl(  # type: ignore[attr-defined]
        prune_min_cache_prefix_depth=None,
        prune_soft_token_threshold=24_000,
        prune_stable_prefix_messages=4,
        prune_recent_messages_protected=6,
    )
    soul._context = SimpleNamespace(token_count_with_pending=0)  # type: ignore[attr-defined]

    # Below soft threshold: dynamic tail-band floor protects the middle band.
    below_floor = soul._cache_depth_floor(100, current_tokens=20_000)
    assert below_floor == 100 - (6 + 8) == 86

    # Above soft threshold: floor unlocks the middle band down to stable prefix.
    above_floor = soul._cache_depth_floor(100, current_tokens=30_000)
    assert isinstance(above_floor, int)
    assert above_floor == 4
    assert above_floor <= soul._loop_control.prune_stable_prefix_messages
    assert above_floor < below_floor

    # Falls back to context.token_count_with_pending when current_tokens is None.
    soul._context.token_count_with_pending = 50_000
    assert soul._cache_depth_floor(100) == 4
    soul._context.token_count_with_pending = 10_000
    assert soul._cache_depth_floor(100) == 86

    # Never exceeds history_len.
    assert soul._cache_depth_floor(3, current_tokens=30_000) == 3

    # Explicit positive prune_min_cache_prefix_depth always wins.
    soul._loop_control.prune_min_cache_prefix_depth = 12
    assert soul._cache_depth_floor(100, current_tokens=30_000) == 12
    assert soul._cache_depth_floor(100, current_tokens=1_000) == 12

    # Explicit 0 disables the floor (returns None) even above soft threshold.
    soul._loop_control.prune_min_cache_prefix_depth = 0
    assert soul._cache_depth_floor(100, current_tokens=30_000) is None
    assert soul._cache_depth_floor(100, current_tokens=1_000) is None

    # soft_prune_token_threshold == 0 keeps legacy tail-band behavior.
    soul._loop_control.prune_min_cache_prefix_depth = None
    soul._loop_control.prune_soft_token_threshold = 0
    assert soul._cache_depth_floor(100, current_tokens=500_000) == 86


def _make_think(step: int) -> str:
    unit = (
        f"Step {step} reasoning block: analyze constraint propagation and verify "
        "invariants step by step. "
    )
    return (unit * (10_000 // len(unit) + 1))[:10_000]


def _make_tool_output(step: int) -> str:
    unit = f"Module {step} export: def compute_value_{step}(x): return x * 3 + {step}\n"
    return (unit * (4_000 // len(unit) + 1))[:4_000]


@pytest.mark.asyncio
async def test_d4_12_request_long_session_simulation_on_1m_window(
    runtime: Runtime, tmp_path: Path
) -> None:
    """12 consecutive requests on a 1M window with worker soft-prune defaults.

    Uses a real ``KimiSoul`` instance (real ``__init__`` -> real ``_pruner``),
    its real ``_cache_depth_floor`` and ``_current_turn_index_for``, and real
    ``Context`` storage (Layer 1 pruning stays non-destructive on stored history,
    exactly like ``KimiSoul._step``).
    """
    lc = runtime.config.loop_control
    lc.non_interactive = True
    _apply_worker_cost_defaults(lc, {})
    assert lc.prune_soft_token_threshold == 24_000
    assert lc.prune_elide_thinking is True
    # prune_cooldown_steps is NOT a worker cost default (interactive default 4):
    # with a 4-step cooldown 3 of every 4 steps skip pruning regardless of size,
    # masking the soft ceiling over a short 12-request horizon. Pin step cooldown
    # to 1 so every request above the soft ceiling applies the ceiling policy.
    lc.prune_cooldown_steps = 1
    runtime.llm = LLM(
        chat_provider=runtime.llm.chat_provider,
        max_context_size=1_000_000,
        capabilities=set(),
    )

    agent = Agent(
        name="Long Session Simulation Agent",
        system_prompt="Simulation system prompt.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    context = Context(file_backend=tmp_path / "sim_history.jsonl")
    soul = KimiSoul(agent, context=context)

    assert soul._pruner._soft_prune_token_threshold == 24_000
    assert soul._pruner._elide_thinking is True

    window = 1_000_000
    unpruned_per_request: list[int] = []
    pruned_per_request: list[int] = []
    prune_usages: list[float] = []
    last_pruned_messages: list[Any] = []
    original_thinks: list[str] = []

    for turn in range(1, 13):
        user_msg = _user_message(turn)
        await context.append_message(user_msg)
        soul._current_turn_user_message = user_msg
        soul._current_turn_start_history_index = len(context.history) - 1

        stored_history = list(context.history)
        tokens_now = count_message_tokens(stored_history)
        await context.update_token_count(tokens_now)
        assert context.token_count_with_pending == tokens_now

        context_usage = tokens_now / window
        unpruned_per_request.append(tokens_now)

        # Mirror KimiSoul._step's pruning call (lines ~5806-5815).
        floor = soul._cache_depth_floor(len(stored_history), current_tokens=tokens_now)
        prune_result = soul._pruner.prune(
            stored_history,
            current_step=turn,
            context_usage=context_usage,
            max_context_size=window,
            model=None,
            current_turn_index=soul._current_turn_index_for(stored_history),
            min_cache_prefix_depth=floor,
            protected_refs=None,
        )
        pruned_messages = list(prune_result.messages)
        pruned_tokens = count_message_tokens(pruned_messages)
        pruned_per_request.append(pruned_tokens)
        last_pruned_messages = pruned_messages

        if prune_result.earliest_removed_index is not None:
            assert prune_result.freed_tokens > 0
            prune_usages.append(context_usage)

        # Append this turn's assistant output (~10K chars ThinkPart ≈ 2.5K tokens)
        # and its ~4K-char tool result (~1K tokens) for the next request.
        think_text = _make_think(turn)
        original_thinks.append(think_text)
        call_id = f"call_step_{turn}"
        asst = _assistant_message(think_text, call_id, turn)
        tool = _tool_message(_make_tool_output(turn), call_id)
        await context.append_message([asst, tool])
        await context.update_token_count(count_message_tokens(list(context.history)))

    # 1) Soft pruning actually fires, far below context_usage = 0.1 on 1M window.
    assert prune_usages, "soft pruning never fired during the 12-request simulation"
    assert min(prune_usages) < 0.1
    assert min(prune_usages) < 0.05
    assert min(prune_usages) >= 24_000 / window

    # 2) Total replayed prompt tokens drop dramatically (< 65% of unpruned replay).
    total_unpruned = sum(unpruned_per_request)
    total_pruned = sum(pruned_per_request)
    ratio = total_pruned / total_unpruned
    assert ratio < 0.65, (
        f"pruned replay {total_pruned} / unpruned {total_unpruned} = {ratio:.3f} >= 0.65"
    )

    # 3) Peak single-request prompt stays bounded (soft ceiling holds the tail flat).
    assert max(pruned_per_request) < max(unpruned_per_request)
    assert max(pruned_per_request) < 25_000
    assert max(pruned_per_request[7:]) < 18_000
    assert pruned_per_request[-1] < unpruned_per_request[-1] * 0.5

    # 4) Old ThinkParts became compact non-empty [thinking-elided: ...] stubs while
    #    recent turns' reasoning stays verbatim.
    assistant_thinks: list[tuple[int, str]] = []
    for idx, msg in enumerate(last_pruned_messages):
        if msg.role != "assistant":
            continue
        for part in msg.content:
            if isinstance(part, ThinkPart):
                assistant_thinks.append((idx, part.think))

    stubs = [t for _, t in assistant_thinks if t.startswith(_THINK_ELISION_MARKER)]
    assert len(stubs) >= 4, f"expected old ThinkPart stubs, got {len(stubs)}"
    for stub in stubs:
        assert 0 < len(stub) < 120
        assert stub.endswith("]")

    # At request 12 the history holds completed assistant turns 1..11 (turn 12's
    # assistant reply has not been generated yet). The last two completed turns
    # (turns 10 and 11) sit inside the protected recency window -> verbatim.
    think_values = [t for _, t in assistant_thinks]
    for recent_think in (original_thinks[-2], original_thinks[-3]):
        assert recent_think in think_values
        assert len(recent_think) == 10_000

    # 5) Tool pairing is never broken by soft pruning.
    assert validate_tool_call_pairing(last_pruned_messages, strict=True) is True


@pytest.mark.asyncio
async def test_d4_single_turn_benchmark_session_prunes_with_default_cooldown_and_sticky_replay(
    runtime: Runtime, tmp_path: Path
) -> None:
    """Real single-turn benchmark shape: 1 user prompt at index 0 + 16 steps,
    with default ``prune_cooldown_steps=4`` and Layer-1 sticky elision replay.
    """
    lc = runtime.config.loop_control
    lc.non_interactive = True
    _apply_worker_cost_defaults(lc, {})
    assert lc.prune_soft_token_threshold == 24_000
    assert lc.prune_stable_prefix_messages == 1
    assert lc.prune_recent_messages_protected == 4
    assert lc.prune_cooldown_steps == 2
    assert lc.prune_elide_thinking is True
    runtime.llm = LLM(
        chat_provider=runtime.llm.chat_provider,
        max_context_size=1_000_000,
        capabilities=set(),
    )

    agent = Agent(
        name="Single-Turn Benchmark Agent",
        system_prompt="Simulation system prompt.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    context = Context(file_backend=tmp_path / "single_turn_history.jsonl")
    soul = KimiSoul(agent, context=context)

    # Single user prompt for the entire non-interactive task -> current_turn_index == 0.
    opening_user = _user_message(0)
    await context.append_message(opening_user)
    soul._current_turn_user_message = opening_user
    soul._current_turn_start_history_index = 0

    window = 1_000_000
    unpruned_per_request: list[int] = []
    sent_per_request: list[int] = []
    prune_steps: list[int] = []
    last_sent: list[Message] = []
    original_thinks: list[str] = []

    for step in range(1, 17):
        raw_history = list(context.history)
        tokens_now = count_message_tokens(raw_history)
        await context.update_token_count(tokens_now)
        unpruned_per_request.append(tokens_now)

        # Exact KimiSoul._step Layer-1 sequence: sticky replay -> prune().
        history_for_llm = soul._pruner.apply_sticky_elisions(raw_history)
        current_turn_idx = soul._current_turn_index_for(history_for_llm)
        assert current_turn_idx == 0
        floor = soul._cache_depth_floor(len(history_for_llm), current_tokens=tokens_now)
        prune_result = soul._pruner.prune(
            history_for_llm,
            current_step=step,
            context_usage=tokens_now / window,
            max_context_size=window,
            model=None,
            current_turn_index=current_turn_idx,
            min_cache_prefix_depth=floor,
            protected_refs=None,
        )
        if prune_result.earliest_removed_index is not None:
            history_for_llm = list(prune_result.messages)
            prune_steps.append(step)

        sent_tokens = count_message_tokens(history_for_llm)
        sent_per_request.append(sent_tokens)
        last_sent = history_for_llm

        # Verify cooldown steps never bounce back to unpruned token counts once pruned.
        if prune_steps and step > prune_steps[0]:
            assert sent_tokens < tokens_now, (
                f"step {step} bounced back to unpruned size ({sent_tokens} vs {tokens_now})"
            )

        think_text = _make_think(step)
        original_thinks.append(think_text)
        call_id = f"single_turn_call_{step}"
        await context.append_message(
            [_assistant_message(think_text, call_id, step), _tool_message(_make_tool_output(step), call_id)]
        )
        await context.update_token_count(count_message_tokens(list(context.history)))

    # 1) Soft pruning fired at least twice over the 16-step single-turn session.
    assert len(prune_steps) >= 2, f"expected >=2 prune passes, got {prune_steps}"
    # 2) Opening user prompt at index 0 is preserved verbatim.
    assert last_sent[0] == opening_user
    # 3) Tail prompt tokens stay well below unpruned size (no unbounded replay).
    assert sent_per_request[-1] < unpruned_per_request[-1] * 0.65
    assert sum(sent_per_request) < sum(unpruned_per_request) * 0.80
    # 4) Old ThinkParts are elided while recent turns stay verbatim.
    last_thinks = [
        part.think
        for msg in last_sent
        if msg.role == "assistant"
        for part in msg.content
        if isinstance(part, ThinkPart)
    ]
    elided_thinks = [t for t in last_thinks if t.startswith(_THINK_ELISION_MARKER)]
    assert len(elided_thinks) >= 4
    assert original_thinks[-2] in last_thinks
    assert validate_tool_call_pairing(last_sent, strict=True) is True

    # 5) Recalled prune_ref overrides sticky elision; reset_cooldown clears sticky state.
    first_ref = elided_thinks[0].split()[1].rstrip(",")
    restored = soul._pruner.apply_sticky_elisions(
        list(context.history), protected_refs={first_ref}
    )
    restored_thinks = [
        part.think
        for msg in restored
        if msg.role == "assistant"
        for part in msg.content
        if isinstance(part, ThinkPart)
    ]
    assert sum(1 for t in restored_thinks if t.startswith(_THINK_ELISION_MARKER)) < len(
        elided_thinks
    )
    soul._pruner.reset_cooldown()
    after_reset = soul._pruner.apply_sticky_elisions(list(context.history))
    assert after_reset == list(context.history)


def _user_message(turn: int) -> Message:
    return Message(
        role="user",
        content=[TextPart(text=f"Turn {turn}: inspect module {turn} and verify the invariants.")],
    )


def _assistant_message(think_text: str, call_id: str, turn: int) -> Message:
    return Message(
        role="assistant",
        content=[ThinkPart(think=think_text), TextPart(text=f"Inspecting module {turn}.")],
        tool_calls=[
            KosongToolCall(
                id=call_id,
                function=KosongToolCall.FunctionBody(
                    name="read",
                    arguments=orjson.dumps({"file_path": f"src/mod_{turn}.py"}).decode(),
                ),
            )
        ],
    )


def _tool_message(text: str, call_id: str) -> Message:
    return Message(role="tool", content=[TextPart(text=text)], tool_call_id=call_id)


# ---------------------------------------------------------------------------
# 5. D-5 / §4.5 — advisory convergence gate & soft-ceiling wrap-up clause
# ---------------------------------------------------------------------------


def test_d5_worker_convergence_gate_and_soft_ceiling_wrap_up_prompt() -> None:
    lc_worker = _worker_loop_control()
    assert lc_worker.convergence_gate_enabled is True
    assert lc_worker.verification_gate_enabled is False

    # Interactive LoopControl defaults stay untouched.
    lc_interactive = LoopControl()
    assert lc_interactive.convergence_gate_enabled is False
    assert lc_interactive.verification_gate_enabled is False
    assert lc_interactive.compaction_soft_token_threshold == 0
    assert lc_interactive.compaction_large_window_cap == 0
    assert lc_interactive.prune_soft_token_threshold == 48_000
    assert lc_interactive.deferred_catalog_extensions_only is False
    assert lc_interactive.skill_catalog_include_builtin is True
    assert lc_interactive.worker_guidance_enabled is True
    assert lc_interactive.tool_guidance_enabled is True

    # Explicit False override in worker config still wins.
    lc_worker_off = _worker_loop_control(convergence_gate_enabled=False)
    assert lc_worker_off.convergence_gate_enabled is False

    from kimix.utils.system_prompt import SystemPromptType, get_system_prompt

    prompt_fn = get_system_prompt(
        yolo=True, work_dir="C:/ws", agent_role=SystemPromptType.Worker
    )
    prompt = prompt_fn(
        SimpleNamespace(
            config=SimpleNamespace(loop_control=lc_worker),
            builtin_args=SimpleNamespace(
                KIMI_OS="Windows", KIMI_WORK_DIR="C:/ws", KIMI_SKILLS=""
            ),
        )
    )
    assert "Once a targeted test passes after your last edit, stop" in prompt
    assert "soft ceiling, wrap up and report immediately" in prompt

    # The advisory convergence gate itself never force-stops a tool-calling step
    # in KimiSoul (its directives ride tool results so the model gets another step).
    from kimi_cli.soul.convergence_gate import ConvergenceGate

    gate = ConvergenceGate.from_loop_control(lc_worker)
    assert gate.enabled is True
