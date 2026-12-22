"""Tests that an auto-restarted Session resumes the prior conversation context."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from kaos.path import KaosPath
from kimi_cli.soul import SessionRestartRequired
from kimi_cli.soul.context import Context
from kimi_cli.soul.kimisoul import (
    KimiSoul,
    _find_resumable_turn_user_message,
)
from kimi_cli.wire.types import TextPart
from kosong.chat_provider import APIStatusError
from kosong.message import Message
from kosong.message import TextPart as MessageTextPart
from kosong.message import ToolCall

from kimi_agent_sdk._session import Session


class _FakeChatProvider:
    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


@dataclass
class _FakeLLM:
    chat_provider: _FakeChatProvider


@dataclass
class _FakeRuntime:
    llm: _FakeLLM | None


@dataclass
class _FakeAgent:
    toolset: Any = None


@dataclass
class _FakeSoul:
    agent: _FakeAgent
    _runtime: _FakeRuntime
    _loop_control: Any = None

    async def close(self) -> None:
        pass


@dataclass
class _FakeWireFile:
    path: Path


@dataclass
class _FakeCLISession:
    work_dir: KaosPath
    session_id: str
    context_file: Path
    dir: Path
    wire_file: _FakeWireFile
    custom_data: dict[str, Any] = field(default_factory=dict)
    custom_config: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.session_id



class _FakeCLI:
    """Fake CLI whose first run raises SessionRestartRequired and second succeeds."""

    calls: int = 0

    def __init__(self, session: _FakeCLISession) -> None:
        self.session = session
        self.soul = _FakeSoul(
            agent=_FakeAgent(),
            _runtime=_FakeRuntime(llm=_FakeLLM(chat_provider=_FakeChatProvider())),
        )

    async def run(
        self,
        user_input: Any,
        cancel_event: Any,
        *,
        merge_wire_messages: bool = False,
    ) -> Any:
        if _FakeCLI.calls == 0:
            _FakeCLI.calls += 1
            raise SessionRestartRequired(
                "simulated failure",
                original_error=APIStatusError(500, "Internal Server Error"),
            )
        _FakeCLI.calls += 1
        yield TextPart(text="success after restart")


def _make_session(
    tmp_path: Path, cli_cls: Any = None
) -> tuple[Session, _FakeCLISession, Path, Path]:
    work_dir = KaosPath.unsafe_from_local_path(tmp_path)
    session_dir = tmp_path / "sessions" / "s1"
    session_dir.mkdir(parents=True)
    context_file = session_dir / "context.jsonl"
    context_file.write_text('{"role": "user", "content": "previous turn"}\n', encoding="utf-8")
    state_file = session_dir / "state.json"
    state_file.write_text("{}", encoding="utf-8")
    wire_file_path = session_dir / "wire.jsonl"
    cli_session = _FakeCLISession(
        work_dir=work_dir,
        session_id="s1",
        context_file=context_file,
        dir=session_dir,
        wire_file=_FakeWireFile(wire_file_path),
        custom_data={"key": "value"},
        custom_config={},
    )
    cli = (cli_cls or _FakeCLI)(cli_session)
    session = Session(cli)
    session._create_kwargs = {"yolo": True}
    return session, cli_session, context_file, state_file


@pytest.mark.asyncio
async def test_prompt_restart_preserves_context(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """After a SessionRestartRequired the session must resume, not start fresh."""
    _FakeCLI.calls = 0
    session, _old_cli_session, context_file, state_file = _make_session(tmp_path)

    import kimi_agent_sdk._session as session_mod

    find_called = False
    create_called = False
    captured_kwargs: dict[str, Any] = {}

    async def fake_find(
        work_dir: KaosPath, session_id: str, _sessions_dir: Any = None
    ) -> _FakeCLISession:
        nonlocal find_called
        find_called = True
        return _old_cli_session

    async def fake_create(cli_session: _FakeCLISession, **kwargs: Any) -> _FakeCLI:
        nonlocal create_called
        create_called = True
        captured_kwargs.update(kwargs)
        return _FakeCLI(cli_session)

    monkeypatch.setattr(session_mod.CliSession, "find", classmethod(lambda cls, *a, **kw: fake_find(*a, **kw)))
    monkeypatch.setattr(session_mod.CliSession, "create", classmethod(lambda cls, *a, **kw: fake_create(a[1] if len(a) > 1 else None, **kw)))
    monkeypatch.setattr(session_mod.KimiCLI, "create", classmethod(lambda cls, *a, **kw: fake_create(a[0] if a else None, **kw)))

    messages: list[Any] = []
    async for msg in session.prompt("hello", max_restarts=1):
        messages.append(msg)

    # Prior context/state must survive the restart.
    assert context_file.exists(), "context.jsonl was deleted during restart"
    assert "previous turn" in context_file.read_text(encoding="utf-8")
    assert state_file.exists(), "state.json was deleted during restart"

    # The fixed implementation must reload the existing session, not create a new one.
    assert find_called, "CliSession.find should be used to resume the existing session"

    # The new CLI must be told that it is resuming an existing session.
    assert captured_kwargs.get("resumed") is True

    # Custom data attached to the old session must be carried over.
    assert session._cli.session.custom_data.get("key") == "value"

    texts = [m.text for m in messages if isinstance(m, TextPart)]
    assert any("Connection lost" in t for t in texts)
    assert any("success after restart" in t for t in texts)


# ---------------------------------------------------------------------------
# D7: restarts must not duplicate the user prompt; D12.1: max_restarts override
# ---------------------------------------------------------------------------


class _ContextFakeCLI:
    """Fake CLI mirroring KimiSoul's turn-start user-message dedup on a real Context.

    Each CLI instance restores the persisted context (like ``KimiCLI.create(...,
    resumed=True)`` after a session restart) and runs the production
    ``KimiSoul._append_or_reuse_turn_user_message`` helper before failing or
    succeeding.  A correct implementation appends the user prompt only once
    across restarts.
    """

    fail_times: int = 0
    run_calls: int = 0

    def __init__(self, session: _FakeCLISession) -> None:
        self.session = session
        self.soul = _FakeSoul(
            agent=_FakeAgent(),
            _runtime=_FakeRuntime(llm=_FakeLLM(chat_provider=_FakeChatProvider())),
        )
        self._context: Context | None = None

    async def _ensure_context(self) -> Context:
        if self._context is None:
            context = Context(self.session.context_file)
            await context.restore()
            self._context = context
        return self._context

    async def run(
        self,
        user_input: Any,
        cancel_event: Any,
        *,
        merge_wire_messages: bool = False,
    ) -> Any:
        context = await self._ensure_context()
        soul_like = SimpleNamespace(
            _context=context,
            _current_turn_user_text=user_input if isinstance(user_input, str) else "",
            _current_turn_user_message=None,
            _current_turn_start_history_index=0,
            _loop_control=SimpleNamespace(constraint_ledger_enabled=False),
            _constraint_ledger=None,
        )
        message = Message(role="user", content=user_input)
        await KimiSoul._append_or_reuse_turn_user_message(soul_like, message)
        # Release the JSONL handle before the simulated teardown/restart
        # (Windows rejects a second open while a handle is retained).
        await context.close()
        self._context = None
        if _ContextFakeCLI.run_calls < _ContextFakeCLI.fail_times:
            _ContextFakeCLI.run_calls += 1
            raise SessionRestartRequired(
                "simulated failure",
                original_error=APIStatusError(500, "Internal Server Error"),
            )
        _ContextFakeCLI.run_calls += 1
        yield TextPart(text="success after restart")


def _install_restart_fakes(
    monkeypatch: pytest.MonkeyPatch,
    cli_session: _FakeCLISession,
    cli_factory: Any,
) -> dict[str, int]:
    import kimi_agent_sdk._session as session_mod

    counts = {"find": 0}

    async def fake_find(work_dir: KaosPath, session_id: str, _sessions_dir: Any = None) -> _FakeCLISession:
        counts["find"] += 1
        return cli_session

    async def fake_cli_session_create(*args: Any, **kwargs: Any) -> _FakeCLISession:
        return cli_session

    async def fake_cli_create(cli_session_arg: Any, **kwargs: Any) -> Any:
        return cli_factory(cli_session_arg, kwargs)

    monkeypatch.setattr(
        session_mod.CliSession,
        "find",
        classmethod(lambda cls, *a, **kw: fake_find(*a, **kw)),
    )
    monkeypatch.setattr(
        session_mod.CliSession,
        "create",
        classmethod(lambda cls, *a, **kw: fake_cli_session_create(*a, **kw)),
    )
    monkeypatch.setattr(
        session_mod.KimiCLI,
        "create",
        classmethod(lambda cls, *a, **kw: fake_cli_create(a[0] if a else None, **kw)),
    )
    return counts


@pytest.mark.parametrize("fail_times", [1, 2])
@pytest.mark.asyncio
async def test_restart_does_not_duplicate_user_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_times: int
) -> None:
    """After 1 or 2 SessionRestartRequired restarts the prompt appears exactly once."""
    _ContextFakeCLI.fail_times = fail_times
    _ContextFakeCLI.run_calls = 0

    session, cli_session, context_file, _state_file = _make_session(
        tmp_path, cli_cls=_ContextFakeCLI
    )
    counts = _install_restart_fakes(
        monkeypatch, cli_session, lambda cli_s, kwargs: _ContextFakeCLI(cli_s)
    )

    messages = []
    async for msg in session.prompt("hello", max_restarts=2):
        messages.append(msg)

    assert any(
        isinstance(m, TextPart) and "success after restart" in m.text for m in messages
    )
    assert counts["find"] == fail_times
    assert _ContextFakeCLI.run_calls == fail_times + 1

    context = Context(context_file)
    await context.restore()
    user_texts = [
        m.extract_text(" ") for m in context.history if m.role == "user"
    ]
    assert user_texts.count("hello") == 1
    assert user_texts.count("previous turn") == 1
    # The restored pending-message buffer must not double-count either.
    pending_texts = [m.extract_text(" ") for m in context._pending_messages]
    assert pending_texts.count("hello") == 1


@pytest.mark.asyncio
async def test_explicit_max_restarts_zero_is_honored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit max_restarts=0 disables auto-restart completely."""
    _FakeCLI.calls = 0
    session, cli_session, _context_file, _state_file = _make_session(tmp_path)
    counts = _install_restart_fakes(
        monkeypatch, cli_session, lambda cli_s, kwargs: _FakeCLI(cli_s)
    )

    with pytest.raises(APIStatusError):
        async for _ in session.prompt("hello", max_restarts=0):
            pass

    assert counts["find"] == 0
    assert _FakeCLI.calls == 1


@pytest.mark.asyncio
async def test_max_restarts_defaults_to_loop_control_only_when_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """None falls back to LoopControl; an explicit value overrides it."""
    # Case A: max_restarts=None + LoopControl.max_session_restarts=0 -> no restart.
    _FakeCLI.calls = 0
    session_a, cli_a, _ctx_a, _st_a = _make_session(tmp_path / "a")
    session_a._cli.soul._loop_control = SimpleNamespace(max_session_restarts=0)
    counts_a = _install_restart_fakes(
        monkeypatch, cli_a, lambda cli_s, kwargs: _FakeCLI(cli_s)
    )
    with pytest.raises(APIStatusError):
        async for _ in session_a.prompt("hello"):
            pass
    assert counts_a["find"] == 0
    assert _FakeCLI.calls == 1

    # Case B: explicit max_restarts=1 overrides LoopControl=0 and restarts once.
    _FakeCLI.calls = 0
    session_b, cli_b, _ctx_b, _st_b = _make_session(tmp_path / "b")
    session_b._cli.soul._loop_control = SimpleNamespace(max_session_restarts=0)
    counts_b = _install_restart_fakes(
        monkeypatch, cli_b, lambda cli_s, kwargs: _FakeCLI(cli_s)
    )
    messages = []
    async for msg in session_b.prompt("hello", max_restarts=1):
        messages.append(msg)
    assert counts_b["find"] == 1
    assert _FakeCLI.calls == 2
    assert any(
        isinstance(m, TextPart) and "success after restart" in m.text for m in messages
    )


@pytest.mark.asyncio
async def test_resume_after_partial_tool_step_keeps_single_prompt(tmp_path: Path) -> None:
    """A crash mid-turn (assistant tool call + tool result persisted) resumes
    without appending the user prompt again and without double-counting pending."""
    context_file = tmp_path / "context.jsonl"
    tool_call = ToolCall(
        id="call-1",
        function=ToolCall.FunctionBody(name="read", arguments="{}"),
    )
    seed = [
        Message(role="user", content=[MessageTextPart(text="hello")]),
        Message(role="assistant", content=[], tool_calls=[tool_call]),
        Message(role="tool", content="file contents", tool_call_id="call-1"),
    ]
    writer = Context(context_file)
    await writer.restore()
    await writer.append_message(seed)
    await writer.close()

    context = Context(context_file)
    await context.restore()
    assert len(context.history) == 3
    soul_like = SimpleNamespace(
        _context=context,
        _current_turn_user_text="hello",
        _current_turn_user_message=None,
        _current_turn_start_history_index=0,
        _loop_control=SimpleNamespace(constraint_ledger_enabled=False),
        _constraint_ledger=None,
    )
    reused = await KimiSoul._append_or_reuse_turn_user_message(
        soul_like, Message(role="user", content=[MessageTextPart(text="hello")])
    )
    assert reused is True
    assert soul_like._current_turn_start_history_index == 0
    assert len(context.history) == 3
    assert [m.extract_text(" ") for m in context.history].count("hello") == 1
    pending_texts = [m.extract_text(" ") for m in context._pending_messages]
    assert pending_texts.count("hello") == 1
    await context.close()


def test_find_resumable_turn_user_message_contract() -> None:
    """Only an unanswered identical user prompt is treated as resumable."""
    prompt = Message(role="user", content=[MessageTextPart(text="fix the bug")])

    # Fresh context: nothing to resume.
    assert _find_resumable_turn_user_message([], prompt) is None

    # Completed turn (final assistant answer, no tool calls): not resumable.
    history_done = [
        prompt,
        Message(role="assistant", content=[MessageTextPart(text="Done.")]),
    ]
    assert _find_resumable_turn_user_message(history_done, prompt) is None

    # Interrupted turn with partial assistant tool-call + tool result: resumable.
    tool_call = ToolCall(
        id="call-1",
        function=ToolCall.FunctionBody(name="read", arguments="{}"),
    )
    history_partial = [
        prompt,
        Message(role="assistant", content=[], tool_calls=[tool_call]),
        Message(role="tool", content="file contents", tool_call_id="call-1"),
    ]
    resumable = _find_resumable_turn_user_message(history_partial, prompt)
    assert resumable is not None
    index, message = resumable
    assert index == 0
    assert message is prompt

    # A different prompt is never reused.
    other = Message(role="user", content=[MessageTextPart(text="another task")])
    assert _find_resumable_turn_user_message(history_done, other) is None

    # Turn 1 with prepended <git-context> and <repo-map> still matches the raw
    # prompt after restart (startup context is not prepended on non-empty history).
    enriched = Message(
        role="user",
        content=[
            MessageTextPart(
                text="<git-context>\nBranch: main\n</git-context>\n\n<repo-map>\nfoo.py\n</repo-map>"
            ),
            MessageTextPart(text="fix the bug"),
        ],
    )
    resumable_enriched = _find_resumable_turn_user_message([enriched], prompt)
    assert resumable_enriched is not None
    assert resumable_enriched[0] == 0
    assert resumable_enriched[1] is enriched
