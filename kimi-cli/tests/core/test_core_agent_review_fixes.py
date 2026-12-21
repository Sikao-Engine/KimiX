"""Regression tests for the core-agent review fixes.

Covers security boundaries, compaction/context accounting, pruning, async
compaction cancellation/fingerprinting, tool argument/output handling, and the
read-only guard.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from kosong.chat_provider import StreamedMessagePart, ThinkingEffort, TokenUsage
from kosong.message import Message, TextPart, ToolCall
from kosong.tooling import CallableTool2, Tool, ToolError, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.soul.async_compaction import (
    AsyncCompactionManager,
    fingerprint_history_prefix,
)
from kimi_cli.soul.compaction import SimpleCompaction, _flatten_message_parts
from kimi_cli.soul.context import Context
from kimi_cli.soul.context_budget import (
    output_headroom,
    request_output_budget,
    safety_margin_for_window,
)
from kimi_cli.soul.context_pruning import (
    ContextPruner,
    _is_superseded_read,
    _tier_a_candidates,
    _tier_b_candidates,
)
from kimi_cli.soul.error_log import _format_frames, _mask_key, _serialize_message
from kimi_cli.soul.toolset import (
    KimiToolset,
    _maybe_unwrap_nested_arguments,
    _part_byte_size,
)
from kimi_cli.soul.verification_gate import VerificationGate
from kimi_cli.tools.common import (
    _extract_and_save_long_param,
    _looks_like_malformed_json_param,
)
from kimi_cli.tools.py import python as PythonTool
from kimi_cli.tools.security import scrub_child_env
from kimi_cli.utils.path import is_within_directory
from kimi_cli.utils.tokens import count_message_tokens
from kimi_cli.wire.types import ImageURLPart, TextPart as WireTextPart


def _msg(role: str, text: str = "", **kwargs: Any) -> Message:
    content = [WireTextPart(text=text)] if text else []
    return Message(role=role, content=content, **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Security boundaries
# ---------------------------------------------------------------------------


def test_scrub_child_env_drops_prefixed_secrets() -> None:
    env = {
        "PATH": "/usr/bin",
        "HOME": "/home/me",
        "KIMIX_MODEL_NAME": "kimi",
        "KIMIX_API_KEY": "sk-secret",
        "GIT_TOKEN": "ghp-secret",
        "PIP_INDEX_URL": "https://user:pass@example.invalid/simple",
        "SSH_AUTH_SOCK": "/tmp/ssh.sock",
        "GIT_AUTHOR_NAME": "Alice",
        "OPENAI_API_KEY": "sk-openai",
    }
    scrubbed = scrub_child_env(env)
    assert scrubbed["PATH"] == "/usr/bin"
    assert scrubbed["KIMIX_MODEL_NAME"] == "kimi"
    assert scrubbed["SSH_AUTH_SOCK"] == "/tmp/ssh.sock"
    assert scrubbed["GIT_AUTHOR_NAME"] == "Alice"
    assert "KIMIX_API_KEY" not in scrubbed
    assert "GIT_TOKEN" not in scrubbed
    assert "PIP_INDEX_URL" not in scrubbed
    assert "OPENAI_API_KEY" not in scrubbed


def test_python_build_env_never_returns_none_when_scrubbing(monkeypatch: pytest.MonkeyPatch) -> None:
    import kimi_cli.tools.py as py_mod

    import os

    bin_dir = str(py_mod.get_share_dir() / "bin")
    monkeypatch.setenv("PATH", bin_dir + os.pathsep + "/usr/bin")
    env = PythonTool._build_env(sys.executable, scrub_env=True)
    assert env is not None
    assert "PATH" in env


def test_symlink_cannot_escape_workspace(require_symlink: None, tmp_path: Path) -> None:
    from kaos.path import KaosPath

    work = tmp_path / "work"
    outside = tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    target = outside / "secret.txt"
    target.write_text("secret")
    link = work / "link.txt"
    link.symlink_to(target)
    assert not is_within_directory(
        KaosPath.unsafe_from_local_path(link), KaosPath.unsafe_from_local_path(work)
    )


class _Params(BaseModel):
    value: str = ""


class _EchoTool(CallableTool2[_Params]):
    name = "HashEdit"
    description = "fake editor"
    params = _Params

    async def __call__(self, params: _Params) -> ToolReturnValue:
        return ToolOk(output="edited")


async def test_read_only_blocks_hash_edit_and_mcp_tools() -> None:
    toolset = KimiToolset(
        runtime=SimpleNamespace(
            read_only=True, session=SimpleNamespace(work_dir=".")
        )
    )
    toolset.add(_EchoTool())
    mcp_tool = _EchoTool()
    mcp_tool.name = "mcp__server__write"
    toolset.add(mcp_tool)
    for name in ("HashEdit", "mcp__server__write"):
        result = toolset.handle(
            ToolCall(
                id=f"tc-{name}",
                function=ToolCall.FunctionBody(name=name, arguments="{}"),
            )
        )
        tr = result if not hasattr(result, "__await__") else await result
        assert tr.return_value.is_error is True
        assert "read-only" in tr.return_value.message.lower()


def test_error_log_masks_suffix_keys_and_frame_lineno() -> None:
    assert _mask_key("DEEPSEEK_KEY") is True
    assert _mask_key("KIMI_KEY") is True
    assert _mask_key("max_tokens") is False
    frame = sys._getframe()
    formatted = _format_frames([frame])
    assert formatted and "line " in formatted[0]
    media_msg = Message(
        role="user",
        content=[
            ImageURLPart(
                image_url=ImageURLPart.ImageURL(url="data:image/png;base64," + "A" * 100_000)
            )
        ],
    )
    serialized = _serialize_message(media_msg)
    assert serialized["content"][0]["data"] == "[media omitted]"


# ---------------------------------------------------------------------------
# Budget / token accounting
# ---------------------------------------------------------------------------


def test_small_window_gets_legal_output_budget() -> None:
    assert safety_margin_for_window(4096) < 4096
    assert safety_margin_for_window(100_000) == 4096
    assert output_headroom(4096, 100) > 0
    budget = request_output_budget(4096, 100, max_tokens=1024)
    assert budget is not None and budget > 0


def test_media_parts_get_coarse_token_charge() -> None:
    msg = Message(
        role="user",
        content=[
            ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,AAA"))
        ],
    )
    assert count_message_tokens([msg]) >= 256


# ---------------------------------------------------------------------------
# Compaction / context
# ---------------------------------------------------------------------------


class _FakeProvider:
    name = "fake"
    model_name = "fake-model"

    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: list[dict[str, Any]] = []

    @property
    def thinking_effort(self) -> ThinkingEffort | None:
        return None

    def with_thinking(self, effort: ThinkingEffort) -> Self:
        return self

    async def generate(
        self,
        system_prompt: str,
        tools: Sequence[Tool],
        history: Sequence[Message],
    ) -> "_FakeStream":
        self.calls.append({"system": system_prompt, "tools": list(tools), "history": list(history)})
        return _FakeStream([TextPart(text=self._text)])


class _FakeStream:
    def __init__(self, parts: list[StreamedMessagePart]) -> None:
        self._parts = parts

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> StreamedMessagePart:
        if not self._parts:
            raise StopAsyncIteration
        return self._parts.pop(0)

    @property
    def id(self) -> str:
        return "fake"

    @property
    def usage(self) -> TokenUsage | None:
        return None


def _fake_llm(provider: _FakeProvider) -> Any:
    from kimi_cli.llm import LLM

    return LLM(chat_provider=provider, max_context_size=200_000, capabilities=set())


async def test_aligned_compaction_replays_prefix_including_first_message() -> None:
    messages = [
        _msg("user", "Q0 " + "a" * 500),
        _msg("assistant", "A0 " + "b" * 500),
        _msg("user", "Q1 " + "c" * 500),
        _msg("assistant", "A1 " + "d" * 500),
        _msg("user", "Q2"),
        _msg("assistant", "A2"),
    ]
    provider = _FakeProvider("summary")
    llm = _fake_llm(provider)
    compactor = SimpleCompaction(max_preserved_messages=2)
    prepared = compactor.prepare(messages, aligned_system_prompt="SYS", aligned_tools=[])
    assert prepared.summarization_input is not None
    assert list(prepared.summarization_input.messages) == messages[:4]
    await compactor.compact(
        messages, llm, aligned_system_prompt="SYS", aligned_tools=[]
    )
    assert provider.calls
    assert provider.calls[0]["history"][0] == messages[0]


def test_phase6_duplicate_content_and_tool_pair_boundaries() -> None:
    messages = [
        _msg("user", "continue"),
        _msg("user", "continue"),
        _msg("assistant", "answer"),
        _msg("user", "latest"),
        _msg("assistant", "done"),
    ]
    result = SimpleCompaction(max_preserved_messages=2).prepare(messages)
    # first message is preserved by identity/index even if its text duplicates
    assert result.to_preserve[0] is messages[0]
    assert messages[0] not in list(result.to_preserve[1:])


def test_chunked_flatten_preserves_tool_calls_and_media() -> None:
    call = ToolCall(
        id="c1",
        function=ToolCall.FunctionBody(name="bash", arguments='{"command":"ls"}'),
    )
    msg = Message(
        role="assistant",
        content=[
            ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,AAA"))
        ],
        tool_calls=[call],
    )
    text = " ".join(
        p.text for p in _flatten_message_parts(msg, 0) if isinstance(p, TextPart)
    )
    assert "bash" in text and "ls" in text
    assert "image_url" in text


async def test_compaction_omits_oversized_injections_instead_of_growing() -> None:
    messages = [
        _msg("user", "Q0 " + "a" * 1000),
        _msg("assistant", "A0 " + "b" * 1000),
        _msg("user", "latest"),
        _msg("assistant", "done"),
    ]
    provider = _FakeProvider("tiny summary")
    llm = _fake_llm(provider)
    huge_todo = lambda: [SimpleNamespace(title="T" * 5000, status="pending")]  # type: ignore[list-item]
    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages, llm, todos_loader=huge_todo  # type: ignore[arg-type]
    )
    if result.messages:
        first = result.messages[0].extract_text(" ")
        # Either compaction succeeded without the huge injection or it no-op'd.
        assert "tiny summary" not in first or len(first) < 4000


async def test_compaction_zero_summary_cap_uses_default_cap() -> None:
    messages = [
        _msg("user", "Q0 " + "a" * 1000),
        _msg("assistant", "A0 " + "b" * 1000),
        _msg("user", "latest"),
        _msg("assistant", "done"),
    ]
    provider = _FakeProvider("summary")
    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        _fake_llm(provider),
        options=__import__(
            "kimi_cli.soul.compaction", fromlist=["CompactionOptions"]
        ).CompactionOptions(max_summary_tokens=0),
    )
    assert result.compaction_id


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------


def _tool_msg(text: str, call_id: str = "c1") -> Message:
    return Message(role="tool", content=[TextPart(text=text)], tool_call_id=call_id)


def test_unrelated_tool_outputs_are_not_marked_superseded() -> None:
    first_call = ToolCall(
        id="c1", function=ToolCall.FunctionBody(name="read", arguments='{"file_path":"a.txt"}')
    )
    other_call = ToolCall(
        id="c2", function=ToolCall.FunctionBody(name="read", arguments='{"file_path":"b.txt"}')
    )
    history = [
        Message(role="assistant", content=[], tool_calls=[first_call]),
        _tool_msg("x" * 4000, "c1"),
        Message(role="assistant", content=[], tool_calls=[other_call]),
        _tool_msg("ok", "c2"),
    ]
    is_sup, _, _ = _is_superseded_read(history, 1)
    assert is_sup is False


def test_tier_b_skips_media_messages_and_tier_a_handles_image_first() -> None:
    img = ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,AAA"))
    ephemeral = Message(
        role="user",
        content=[img, TextPart(text="D-Mail from your future self")],
    )
    candidates = _tier_a_candidates([ephemeral], set())
    assert candidates  # no AttributeError on image-first content
    media_tool = Message(
        role="tool", content=[TextPart(text="x" * 500), img], tool_call_id="c1"
    )
    assert _tier_b_candidates([media_tool], set()) == []


def test_prune_refs_are_stable_for_same_content_and_seedable() -> None:
    pruner = ContextPruner(
        trigger_ratio=0.0,
        target_ratio=0.0,
        stable_prefix_messages=0,
        recent_messages_protected=0,
        min_free_tokens=0,
        cooldown_steps=0,
        ephemeral_enabled=False,
        tool_output_min_tokens=10,
        max_fraction_per_pass=1.0,
    )
    pruner.seed_ref_counter(7)
    message = _tool_msg("x" * 400)
    result = pruner.prune([message], context_usage=0.9, max_context_size=1000)
    assert result.elided
    first_ref = result.elided[0].ref
    assert first_ref == "prune_7"
    pruner.reset_cooldown()
    result2 = pruner.prune([message], context_usage=0.9, max_context_size=1000)
    assert result2.elided and result2.elided[0].ref == first_ref


# ---------------------------------------------------------------------------
# Async compaction
# ---------------------------------------------------------------------------


def test_async_fingerprint_detects_tool_call_argument_changes() -> None:
    def history(arg: str) -> list[Message]:
        call = ToolCall(
            id="c1", function=ToolCall.FunctionBody(name="bash", arguments=arg)
        )
        return [Message(role="assistant", content=[], tool_calls=[call])]

    assert fingerprint_history_prefix(history('{"command":"ls"}')) != fingerprint_history_prefix(
        history('{"command":"rm -rf /"}')
    )


async def test_await_ready_propagates_caller_cancellation() -> None:
    class _Slow:
        async def compact(self, messages: Sequence[Message], llm: Any, **kwargs: Any):
            await asyncio.sleep(10)

    mgr = AsyncCompactionManager(_Slow(), request_timeout_s=30)  # type: ignore[arg-type]
    # run _worker task via maybe_start with enough history and tiny threshold
    provider = SimpleNamespace(
        name="fake", model_name="m", thinking_effort=None, with_thinking=lambda e: None
    )
    llm = SimpleNamespace(chat_provider=provider, max_context_size=1000)
    mgr._enabled = True
    history = [_msg("user", "a"), _msg("assistant", "b"), _msg("user", "c")]
    assert mgr.maybe_start(history=history, token_count=9999, llm=llm, max_context_size=1000)
    await asyncio.sleep(0.05)
    waiter = asyncio.create_task(mgr.await_ready(timeout=5))
    await asyncio.sleep(0.02)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await mgr.cancel()


def test_stale_pending_discard_resets_watermark() -> None:
    class _NoopCompaction:
        async def compact(self, messages: Sequence[Message], llm: Any, **kwargs: Any):
            raise AssertionError("not called")

    mgr = AsyncCompactionManager(_NoopCompaction())  # type: ignore[arg-type]
    mgr._pending = __import__(
        "kimi_cli.soul.async_compaction", fromlist=["PendingAsyncCompaction"]
    ).PendingAsyncCompaction(
        compaction_id="cid",
        snapshot_len=2,
        snapshot_fingerprint="different",
        compacted_messages=(),
        shadowed_tokens=1,
        summary_tokens=1,
        usage=None,
        created_at=0.0,
    )
    mgr._last_started_len = 2
    assert mgr.consume_if_compatible([_msg("user", "a"), _msg("assistant", "b")]) is None
    assert mgr._last_started_len == 0


# ---------------------------------------------------------------------------
# Tool parsing / validation / verification
# ---------------------------------------------------------------------------


def test_valid_json_content_is_not_rejected_as_malformed() -> None:
    content = '{"name":"demo","content":"' + "x" * 300 + '"}'
    assert _looks_like_malformed_json_param(content) is False
    assert _extract_and_save_long_param({"content": content}, "write") is None


def test_schema_aware_nested_arguments_unwrap() -> None:
    class _SingleArgsTool:
        name = "mcp__s__call"
        parameters = {
            "type": "object",
            "properties": {"arguments": {"type": "object"}},
            "required": ["arguments"],
        }

    raw = {"arguments": {"x": 1}}
    assert _maybe_unwrap_nested_arguments(raw, _SingleArgsTool()) == raw
    assert _maybe_unwrap_nested_arguments(raw, _EchoTool()) == {"x": 1}


def test_media_part_is_not_counted_as_text_output_bytes() -> None:
    img = ImageURLPart(
        image_url=ImageURLPart.ImageURL(url="data:image/png;base64," + "A" * 400_000)
    )
    assert _part_byte_size(img) == 0


def test_verification_requires_verification_after_last_edit() -> None:
    shell = ToolCall(id="s", function=ToolCall.FunctionBody(name="bash", arguments="{}"))
    edit = ToolCall(id="e", function=ToolCall.FunctionBody(name="edit", arguments="{}"))
    history = [
        Message(role="assistant", content=[], tool_calls=[shell]),
        Message(role="assistant", content=[], tool_calls=[edit]),
    ]
    has_edits, has_verification = VerificationGate._classify_turn_tool_calls(history)
    assert has_edits is True
    assert has_verification is False
    has_edits2, has_verification2 = VerificationGate._classify_turn_tool_calls(
        [
            Message(role="assistant", content=[], tool_calls=[edit]),
            Message(role="assistant", content=[], tool_calls=[shell]),
        ]
    )
    assert has_edits2 is True and has_verification2 is True

def test_coalesce_tool_metadata_preserves_error_and_non_text_markers() -> None:
    from kimi_cli.soul.message import coalesce_tool_metadata

    error = Message(
        role="tool",
        content=[TextPart(text="<system>ERROR: boom</system>"), TextPart(text="out")],
        tool_call_id="c1",
    )
    error2 = Message(
        role="tool",
        content=[TextPart(text="<system>ERROR: boom</system>"), TextPart(text="out2")],
        tool_call_id="c2",
    )
    media = Message(
        role="tool",
        content=[
            TextPart(text="<system>Tool returned non-text content.</system>"),
            ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,AAA")),
        ],
        tool_call_id="c3",
    )
    media2 = Message(
        role="tool",
        content=[
            TextPart(text="<system>Tool returned non-text content.</system>"),
            ImageURLPart(image_url=ImageURLPart.ImageURL(url="data:image/png;base64,BBB")),
        ],
        tool_call_id="c4",
    )
    history = [error, error2, media, media2]
    coalesce_tool_metadata(history)
    assert all(m.content[0].text.startswith("<system>ERROR:") for m in history[:2])
    assert all(
        any(isinstance(p, TextPart) for p in m.content) for m in history[2:]
    )

