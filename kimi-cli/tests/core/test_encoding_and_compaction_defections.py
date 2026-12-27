"""Regression tests for encoding, compaction, overflow, and hook defection fixes."""

from __future__ import annotations

import codecs
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from kosong.chat_provider import APIStatusError
from kosong.message import Message, ToolCall

from kimi_cli.soul import context_overflow
from kimi_cli.soul.compaction import (
    CompactMode,
    CompactionOptions,
    SimpleCompaction,
)
from kimi_cli.tools.common import SmartStreamDecoder, read_text_auto_encoding
from kimi_cli.tools.file.bash.bash_tool import Bash
from kimi_cli.tools.file.bash.pwsh_tool import Powershell, _PWSH_CONSOLE_INIT
from kimi_cli.tools.py import python as PythonTool
from kimi_cli.wire.types import TextPart


# ---------------------------------------------------------------------------
# SmartStreamDecoder & read_text_auto_encoding
# ---------------------------------------------------------------------------


def test_smart_stream_decoder_strips_utf8_bom() -> None:
    dec = SmartStreamDecoder()
    raw = codecs.BOM_UTF8 + "你好世界\n".encode("utf-8")
    out = dec.decode(raw[:2]) + dec.decode(raw[2:]) + dec.decode(b"", final=True)
    assert out == "你好世界\n"
    assert not out.startswith("\ufeff")


@pytest.mark.parametrize(
    ("bom", "encoding"),
    [
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF32_BE, "utf-32-be"),
    ],
)
def test_smart_stream_decoder_handles_unicode_boms_across_chunk_splits(
    bom: bytes, encoding: str
) -> None:
    dec = SmartStreamDecoder()
    text = "line1 中文\nline2 café\n"
    raw = bom + text.encode(encoding)
    # Split byte-by-byte so BOM detection and multi-byte units span chunks.
    parts = [dec.decode(raw[i : i + 1]) for i in range(len(raw))]
    parts.append(dec.decode(b"", final=True))
    assert "".join(parts) == text


def test_smart_stream_decoder_handles_short_non_bom_stream() -> None:
    dec = SmartStreamDecoder()
    assert dec.decode(b"ok\n") == "ok\n"
    assert dec.decode(b"", final=True) == ""


@pytest.mark.parametrize(
    ("bom", "encoding"),
    [
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF32_BE, "utf-32-be"),
    ],
)
def test_read_text_auto_encoding_strips_boms(
    tmp_path: Path, bom: bytes, encoding: str
) -> None:
    p = tmp_path / "script.txt"
    text = "echo 你好\n"
    p.write_bytes(bom + text.encode(encoding))
    assert read_text_auto_encoding(p) == text


def test_read_text_auto_encoding_local_codepage_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: "cp936")
    p = tmp_path / "gbk.ps1"
    text = "Write-Host '中文测试'\n"
    p.write_bytes(text.encode("cp936"))
    assert read_text_auto_encoding(p) == text


def test_script_file_resolvers_handle_utf8_bom_and_utf16(tmp_path: Path) -> None:
    ps1 = tmp_path / "test.ps1"
    ps1.write_bytes(codecs.BOM_UTF8 + "Write-Host 'hi'\n".encode("utf-8"))
    assert Powershell._resolve_script_file(str(ps1)) == "Write-Host 'hi'\n"

    sh = tmp_path / "test.sh"
    sh.write_bytes(codecs.BOM_UTF16_LE + "#!/bin/sh\necho hi\n".encode("utf-16-le"))
    assert Bash._resolve_script_file(str(sh)) == "#!/bin/sh\necho hi\n"


def test_pwsh_console_init_sets_input_encoding() -> None:
    assert "[Console]::InputEncoding=[System.Text.Encoding]::UTF8" in _PWSH_CONSOLE_INIT


def test_python_syntax_check_handles_utf8_bom_and_invalid_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bom_py = tmp_path / "bom.py"
    bom_py.write_bytes(codecs.BOM_UTF8 + "x = 1\n".encode("utf-8"))

    bad_py = tmp_path / "bad.py"
    bad_py.write_bytes(b"\x80\x81\x82")

    monkeypatch.setattr("kimi_cli.tools.common._local_ansi_codepage", lambda: None)
    tool = object.__new__(PythonTool)
    tool._python_config = lambda: {"check_syntax": True}  # type: ignore[method-assign]
    params = SimpleNamespace(code="")

    assert tool._syntax_check_error(params, str(bom_py), is_file_mode=True) is None
    err = tool._syntax_check_error(params, str(bad_py), is_file_mode=True)
    assert err is not None
    assert "Failed to read script for syntax check" in err.message


# ---------------------------------------------------------------------------
# Context overflow markers & compaction fixes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "msg",
    [
        "This request exceeds the context window of this model.",
        "Input exceeds token limit (128000).",
        "Range of input length should be [1, 131072]",
        "Request payload is too large for the model.",
    ],
)
def test_context_overflow_detects_additional_provider_markers(msg: str) -> None:
    err = APIStatusError(status_code=400, message=msg)
    assert context_overflow.is_context_overflow_error(err)


@pytest.mark.asyncio
async def test_compaction_generate_forbids_tool_calls_when_tools_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kosong.tooling import Tool

    compactor = SimpleCompaction(max_preserved_messages=2)
    msgs = [
        Message(role="user", content=[TextPart(text="hello " * 40)]),
        Message(role="assistant", content=[TextPart(text="world " * 40)]),
        Message(role="user", content=[TextPart(text="keep 1")]),
        Message(role="assistant", content=[TextPart(text="keep 2")]),
    ]
    llm = SimpleNamespace(
        model_name="fake-model",
        max_context_size=128_000,
        model_config=SimpleNamespace(max_tokens=4000),
        chat_provider=SimpleNamespace(thinking_effort="off"),
    )
    seen_history: list[Message] = []

    async def fake_generate(**kwargs):
        seen_history.extend(kwargs["history"])
        return SimpleNamespace(
            message=Message(role="assistant", content=[TextPart(text="short summary")]),
            usage=None,
        )

    monkeypatch.setattr("kimi_cli.soul.compaction.kosong.generate", fake_generate)
    dummy_tool = Tool(name="dummy", description="d", parameters={"type": "object"})
    await compactor.compact(
        msgs,
        llm,
        aligned_system_prompt="sys",
        aligned_tools=[dummy_tool],
    )
    assert seen_history
    assert "Do NOT call any tools" in seen_history[-1].extract_text(" ")


def test_compaction_prepare_tolerates_unbalanced_tool_history() -> None:
    compactor = SimpleCompaction(max_preserved_messages=2, balanced_cuts=True)
    # Orphan tool message with no preceding tool call.
    msgs = [
        Message(role="user", content=[TextPart(text="start")]),
        Message(role="tool", content=[TextPart(text="orphan")], tool_call_id="c_bad"),
        Message(role="assistant", content=[TextPart(text="ok")]),
        Message(role="user", content=[TextPart(text="recent user")]),
        Message(role="assistant", content=[TextPart(text="recent assistant")]),
    ]
    prep = compactor.prepare(msgs)
    assert prep.compact_message is not None
    assert len(prep.to_preserve) >= 2


@pytest.mark.asyncio
async def test_chunked_compaction_keeps_fallback_excerpt_on_empty_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compactor = SimpleCompaction(max_preserved_messages=1)
    big_a = "alpha " * 3000
    big_b = "beta " * 3000
    msgs = [
        Message(role="user", content=[TextPart(text="goal")]),
        Message(role="assistant", content=[TextPart(text=big_a)]),
        Message(role="user", content=[TextPart(text=big_b)]),
        Message(role="assistant", content=[TextPart(text="tail")]),
    ]
    llm = SimpleNamespace(
        model_name="fake-model",
        max_context_size=6000,
        model_config=SimpleNamespace(max_tokens=500),
        chat_provider=SimpleNamespace(thinking_effort="off"),
    )

    calls = 0

    async def fake_step(**_kwargs):
        nonlocal calls
        calls += 1
        # First chunk returns empty visible text; subsequent chunks summarize.
        if calls == 1:
            return SimpleNamespace(message=Message(role="assistant", content=[]), usage=None)
        return SimpleNamespace(
            message=Message(role="assistant", content=[TextPart(text="summary ok")]),
            usage=None,
        )

    monkeypatch.setattr("kimi_cli.soul.compaction.kosong.step", fake_step)
    res = await compactor.compact(
        msgs,
        llm,
        options=CompactionOptions(max_summary_tokens=250),
    )
    assert calls >= 1
    combined = res.messages[0].extract_text(" ")
    assert "fallback excerpt" in combined or "alpha" in combined


@pytest.mark.asyncio
async def test_compact_context_impl_honors_direct_mode_and_avoid_cascade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimi_cli.soul.kimisoul import KimiSoul

    monkeypatch.setattr("kimi_cli.soul.kimisoul.wire_send", lambda _msg: None)
    captured: dict = {}

    async def fake_compact(history, llm, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            messages=list(history),
            usage=None,
            compaction_id="",
            shadowed_tokens=0,
        )

    soul = object.__new__(KimiSoul)
    soul._runtime = SimpleNamespace(
        llm=SimpleNamespace(
            max_context_size=128_000,
            chat_provider=SimpleNamespace(model_name="fake"),
        ),
        session=SimpleNamespace(id="s_test", work_dir=None),
    )
    soul._loop_control = SimpleNamespace(
        todo_compact_injection_max_items=20,
        todo_compact_injection_enabled=False,
        compaction_max_summary_tokens=25_000,
        context_overflow_preserve_depth=2,
        max_retries_per_step=1,
    )
    soul._agent = SimpleNamespace(
        toolset=SimpleNamespace(sorted_tools=[]),
        get_system_prompt=lambda: "",
    )
    soul._refresh_skill_catalog_if_dirty = lambda: None
    soul._estimate_context_tokens = lambda _sp: 0
    soul._context = SimpleNamespace(
        history=[],
        token_count=0,
        update_token_count=AsyncMock(),
    )
    soul._compaction = SimpleNamespace(compact=fake_compact)
    soul._hook_engine = SimpleNamespace(trigger=AsyncMock())
    soul._reset_compaction_progress = lambda: None
    soul._ensure_recorder_restored = AsyncMock()
    soul._async_compaction = None
    soul._compaction_ledger = None
    soul._recorder = None
    soul._llm_request_recorder = None
    soul._working_state_store = None
    soul._current_turn_id = ""
    soul._load_unfinished_todos = lambda: []
    soul._load_todo_stack = lambda: []
    soul._load_constraint_ledger_text = lambda: None
    soul._render_constraints_for_compaction = lambda: None
    soul._working_state_for_compaction = lambda: None
    soul._apply_compaction_result = AsyncMock()
    soul._record_compaction_metric = lambda **_kwargs: None
    soul._record_compaction_usage = lambda *_a, **_kw: None
    soul._inject_post_compaction_memories = AsyncMock()

    await soul._compact_context_impl(
        manual=True,
        avoid_cascade=True,
        mode=CompactMode.TECHNICAL,
    )
    assert captured["options"].avoid_cascade is True
    assert captured["options"].mode == CompactMode.TECHNICAL

    captured.clear()
    await soul._compact_context_impl(
        manual=False,
        mode=CompactMode.AGGRESSIVE,
        options=CompactionOptions(preserve_depth_override=1),
        trigger_override="overflow",
    )
    assert captured["options"].mode == CompactMode.AGGRESSIVE
    assert captured["options"].preserve_depth_override == 1


# ---------------------------------------------------------------------------
# RepoMem hook block uses current Python interpreter
# ---------------------------------------------------------------------------


def test_repomem_hook_block_uses_sys_executable() -> None:
    from kimix.memory.hooks import _hook_block

    block = _hook_block()
    assert "KIMIX_PY=" in block
    assert "if [ ! -x \"$KIMIX_PY\" ]; then KIMIX_PY=python; fi" in block
    assert "hooks-event" in block
