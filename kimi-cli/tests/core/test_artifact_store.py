"""Phase 5 Part A tests: durable content-addressed artifact store (D10)."""

from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from kaos.path import KaosPath
from kosong.message import Message
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.metadata import WorkDirMeta
from kimi_cli.session import Session
from kimi_cli.session_state import SessionState
from kimi_cli.soul.artifact_store import (
    ArtifactStore,
    bind_active_session,
    format_artifact_reference,
    get_artifact_store,
    restore_from_session,
)
from kimi_cli.soul.history_index import HistoryIndex
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools.common import (
    _artifact_marker_for_path,
    _maybe_export_output_async,
    _save_original_output_async,
    cleanup_temp_folder,
)
from kimi_cli.tools.recall import RecallParams, RecallTool
from kimi_cli.wire.file import WireFile
from kimi_cli.wire.types import TextPart, ToolCall

_ARTIFACT_RE = re.compile(r"art_[0-9a-f]{16}")


def _make_session(tmp_path: Path, session_id: str = "artifact-session") -> Session:
    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = tmp_path / "sessions"
    session_dir = sessions_dir / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    context_file = session_dir / "context.jsonl"
    context_file.touch(exist_ok=True)
    return Session(
        id=session_id,
        work_dir=KaosPath(str(work_dir)),
        work_dir_meta=WorkDirMeta(path=str(work_dir)),
        context_file=context_file,
        wire_file=WireFile(path=session_dir / "wire.jsonl"),
        state=SessionState(),
        title="Test",
        updated_at=0.0,
        custom_data={},
        custom_config={},
        sessions_dir_override=sessions_dir,
    )


def test_content_addressed_dedupe_queries_and_meta(tmp_path: Path) -> None:
    session = _make_session(tmp_path)
    store = get_artifact_store(session)
    assert isinstance(store, ArtifactStore)

    lines = [f"line {i}: payload value {i * 7}" for i in range(1, 301)]
    text = "\n".join(lines)
    aid = store.store_text(
        text,
        kind="tool_output",
        tool_name="bash",
        command="pytest -q",
        source_path="tests/x.py",
    )
    assert aid is not None
    assert re.fullmatch(r"art_[0-9a-f]{16}", aid)

    # Content-addressed dedupe: same bytes -> same id, no duplicate index line.
    again = store.store_text(text, kind="tool_output")
    assert again == aid
    index_lines = [
        line for line in store.index_path.read_bytes().splitlines() if line.strip()
    ]
    assert len(index_lines) == 1

    assert store.exists(aid)
    meta = store.get_meta(aid)
    assert meta is not None
    assert meta.artifact_id == aid
    assert meta.kind == "tool_output"
    assert meta.tool_name == "bash"
    assert meta.command == "pytest -q"
    assert meta.source_path == "tests/x.py"
    assert meta.byte_size == len(text.encode("utf-8"))
    assert meta.line_count == 300
    assert meta.created_at > 0
    assert meta.ttl_days == 14
    assert meta.version == 1
    assert meta.parent_artifact_id is None
    # Mapping-style metadata access
    assert meta["kind"] == "tool_output"
    assert meta.get("tool_name") == "bash"

    payload = store.payload_path(aid)
    assert payload.is_file()
    assert payload.parent == store.root
    assert payload.read_text(encoding="utf-8") == text

    # Exact line slice reads
    assert store.read_range(aid, start_line=42, max_lines=5) == "\n".join(lines[41:46])
    assert store.read_range(aid, start_line=1, max_lines=120) == "\n".join(lines[:120])
    assert store.read_range(aid, start_line=301, max_lines=10) == ""

    # Regex search with context
    matches = store.search(aid, r"line 42:")
    assert len(matches) == 1
    match = matches[0]
    assert match.line_no == 42
    assert "line 42:" in match.line
    assert match.before == [lines[39], lines[40]]
    assert match.after == [lines[42], lines[43]]

    # Reference format quotes stable ID + recall hint
    ref = format_artifact_reference(meta)
    assert f"[artifact: {aid} |" in ref
    assert "300 lines" in ref
    assert f'recall(artifact_id="{aid}"' in ref

    # store_file stores source path by default and dedupes
    src = tmp_path / "sample.txt"
    src.write_text("alpha\nbeta\n", encoding="utf-8")
    fid = store.store_file(src, kind="edit_diff")
    assert fid is not None
    fmeta = store.get_meta(fid)
    assert fmeta is not None
    assert fmeta.kind == "edit_diff"
    assert fmeta.source_path is not None and fmeta.source_path.endswith("sample.txt")
    assert fmeta.line_count == 2


def test_prune_expired_only_never_deletes_active_artifacts(tmp_path: Path) -> None:
    store = ArtifactStore(
        tmp_path / "sess-prune", retention_days=1000, max_session_bytes=1
    )
    active_id = store.store_bytes(b"active session payload", kind="tool_output")
    expired_id = store.store_bytes(
        b"expired payload", kind="tool_output", ttl_days=0
    )
    assert active_id and expired_id

    removed = store.prune_expired(now=time.time() + 10)
    assert removed == 1
    assert not store.exists(expired_id)
    assert store.get_meta(expired_id) is None
    # Active artifacts are never deleted even when far above the byte cap.
    assert store.exists(active_id)
    assert store.get_meta(active_id) is not None
    assert [m.artifact_id for m in store.list_meta()] == [active_id]

    # Index rewrite leaves only the active artifact line; a fresh/restored
    # store over the same directory sees the same result after restart.
    resumed = restore_from_session(SimpleNamespace(dir=str(tmp_path / "sess-prune")))
    assert resumed is not None
    assert resumed.exists(active_id)
    assert not resumed.exists(expired_id)
    assert len(
        [line for line in resumed.index_path.read_bytes().splitlines() if line.strip()]
    ) == 1

    # Negative TTL means "never expires" and is never pruned.
    pinned = store.store_bytes(b"pinned", kind="tool_output", ttl_days=-1)
    assert pinned is not None
    assert store.prune_expired(now=time.time() + 100 * 86400) == 0
    assert store.exists(pinned)
    assert store.exists(active_id)


async def test_80kb_command_output_survives_cleanup_and_recall(tmp_path: Path) -> None:
    session = _make_session(tmp_path, "resume-artifacts")
    big_lines = [
        f"output line {i:05d} " + ("x" * 40) for i in range(1500)
    ]
    payload = "\n".join(big_lines)
    assert len(payload.encode("utf-8")) > 80_000

    original_payload = payload + "\n# shell original tail marker"
    with bind_active_session(session):
        exported_message = await _maybe_export_output_async(payload)
        original_path = await _save_original_output_async(original_payload, None)

    assert "[artifact: art_" in exported_message
    assert "recall(artifact_id=" in exported_message
    artifact_ids = _ARTIFACT_RE.findall(exported_message)
    assert artifact_ids
    aid = artifact_ids[0]

    assert original_path is not None
    orig_marker = _artifact_marker_for_path(original_path)
    assert "art_" in orig_marker
    assert Path(original_path).is_file()

    store = get_artifact_store(session)
    assert store is not None
    meta = store.get_meta(aid)
    assert meta is not None
    assert meta.kind == "tool_output"
    assert meta.byte_size == len(payload.encode("utf-8"))
    assert meta.line_count == 1500
    orig_id = Path(original_path).name[: -len(".dat")]
    orig_meta = store.get_meta(orig_id)
    assert orig_meta is not None and orig_meta.kind == "shell_original"
    assert orig_meta.line_count == 1501

    # Simulate process exit: temp folder cleanup must not remove durable artifacts.
    cleanup_temp_folder()
    assert store.exists(aid)
    assert store.exists(orig_id)

    # Resume from disk: fresh session object over the same session directory.
    resumed_session = _make_session(tmp_path, "resume-artifacts")
    resumed_store = restore_from_session(resumed_session)
    assert resumed_store is not None
    assert resumed_store.exists(aid)
    assert resumed_store.exists(orig_id)

    runtime = SimpleNamespace(session=resumed_session, history_index=None)
    recall = RecallTool(runtime=runtime)

    # Exact line slice across restart
    read_result = await recall(
        RecallParams(
            artifact_id=aid, artifact_op="read_range", start_line=1, max_lines=50
        )
    )
    assert not read_result.is_error
    assert isinstance(read_result.output, str)
    assert "\n".join(big_lines[:50]) in read_result.output
    assert f"lines 1-50 of 1,500" in read_result.output

    # Regex search across restart
    search_result = await recall(
        RecallParams(
            artifact_id=aid,
            artifact_op="search",
            pattern=r"output line 00420 ",
        )
    )
    assert not search_result.is_error
    assert isinstance(search_result.output, str)
    assert "output line 00420" in search_result.output
    assert "line 421" in search_result.output

    # Meta op
    meta_result = await recall(RecallParams(artifact_id=aid, artifact_op="meta"))
    assert not meta_result.is_error
    assert isinstance(meta_result.output, str)
    assert aid in meta_result.output
    assert "byte_size" in meta_result.output
    assert "tool_output" in meta_result.output
    assert "line_count" in meta_result.output

    # Shell original is recallable by id across restart too
    shell_read = await recall(
        RecallParams(
            artifact_id=orig_id,
            artifact_op="read_range",
            start_line=1498,
            max_lines=4,
        )
    )
    assert not shell_read.is_error
    assert isinstance(shell_read.output, str)
    assert big_lines[1497] in shell_read.output
    assert big_lines[1499] in shell_read.output
    assert "# shell original tail marker" in shell_read.output

    # Unknown artifact is a clean ToolError
    missing = await recall(RecallParams(artifact_id="art_deadbeefdeadbeef"))
    assert missing.is_error
    assert "was not found" in missing.message


def test_recall_params_backward_compatible(tmp_path: Path) -> None:
    defaults = RecallParams()
    assert defaults.query == ""
    assert defaults.prune_ref is None
    assert defaults.turn_id is None
    assert defaults.top_k == 5
    assert defaults.compacted_only is False
    assert defaults.full_text is False
    assert defaults.artifact_id is None
    assert defaults.artifact_op == "read_range"
    assert defaults.start_line == 1
    assert defaults.max_lines == 120
    assert defaults.pattern is None

    explicit = RecallParams(
        query="history",
        artifact_id="art_0123456789abcdef",
        artifact_op="search",
        start_line=3,
        max_lines=10,
        pattern="err",
    )
    assert explicit.query == "history"
    assert explicit.artifact_op == "search"
    assert explicit.start_line == 3
    assert explicit.max_lines == 10


async def test_recall_history_query_still_works(tmp_path: Path) -> None:
    hist = HistoryIndex(jsonl_path=tmp_path / "history.jsonl")
    hist.load()
    try:
        hist.index_messages(
            [Message(role="user", content=[TextPart(text="alpha archived topic")])]
        )
        hist.mark_compacted()
        tool = RecallTool(history_index=hist)
        result = await tool(RecallParams(query="alpha"))
        assert not result.is_error
        assert isinstance(result.output, str)
        assert "archived topic" in result.output
    finally:
        hist.close()


def test_phase4_placeholders_persist_to_artifact_store(tmp_path: Path) -> None:
    session = _make_session(tmp_path, "hooks-artifacts")
    from kimi_cli.tools.file import cmd_diff
    from kimi_cli.tools.file.scope_guard import record_edit_artifact

    cmd_diff.reset_cmd_diff_state(session=session)
    try:
        details = cmd_diff.record_and_diff_details(
            "pytest -q tests/test_hooks.py",
            "FAILED tests/test_hooks.py::test_a - boom\n",
            1,
            session=session,
        )
        assert details is not None
        run = cmd_diff.get_last_run("pytest -q tests/test_hooks.py", session=session)
        assert run is not None
        assert run.output_artifact is not None
        assert run.output_artifact.startswith("art_")
        store = get_artifact_store(session)
        assert store is not None
        cmd_meta = store.get_meta(run.output_artifact)
        assert cmd_meta is not None
        assert cmd_meta.kind == "command_output"
        assert "test_hooks.py::test_a" in store.read_range(run.output_artifact)
    finally:
        cmd_diff.reset_cmd_diff_state(session=session)

    artifact = record_edit_artifact(
        session,
        path="pkg/hooks.py",
        before_text="x = 1\n",
        after_text="x = 2\n",
        patch_id="p-hooks",
    )
    assert artifact is not None
    edit_metas = [m for m in store.list_meta() if m.kind == "edit_diff"]
    assert edit_metas
    assert edit_metas[-1].source_path == "pkg/hooks.py"
    assert edit_metas[-1].get("patch_id") == "p-hooks"


class _EchoParams(BaseModel):
    value: str = ""


class _EchoTool(CallableTool2[_EchoParams]):
    name: str = "EchoTool"
    description: str = "Echoes the value"
    params: type[_EchoParams] = _EchoParams

    async def __call__(self, params: _EchoParams) -> ToolReturnValue:
        return ToolOk(output=params.value)


async def test_toolset_oversized_output_is_stored_as_artifact(tmp_path: Path) -> None:
    session = _make_session(tmp_path, "toolset-artifacts")
    runtime = SimpleNamespace(
        llm=SimpleNamespace(max_context_size=4096),
        read_only=False,
        session=session,
    )
    ts = KimiToolset(runtime=runtime)
    ts.add(_EchoTool())
    large_output = "".join(chr(65 + i % 26) for i in range(200_000))
    tool_call = ToolCall(
        id="tc-artifact",
        function=ToolCall.FunctionBody(
            name="EchoTool",
            arguments='{"value": "' + large_output + '"}',
        ),
    )
    result = ts.handle(tool_call)
    assert isinstance(result, asyncio.Task)
    tr = await result
    assert isinstance(tr.return_value, ToolOk)
    assert tr.return_value.is_error is False
    message = tr.return_value.message
    # Without a callable `recall`, the clean read/grep cut note is used and no
    # uncallable `recall(...)` instruction is sent to the model.
    assert message.startswith("[Output truncated; full output saved to ")
    assert "Read that path with read (offset/limit) or grep to inspect the rest." in message
    assert "recall(" not in message
    assert _ARTIFACT_RE.search(message) is None
    # The artifact is still stored internally for internal recovery.
    store = get_artifact_store(session)
    assert store is not None
    tool_metas = [m for m in store.list_meta() if m.kind == "tool_output"]
    assert len(tool_metas) == 1
    assert tool_metas[0].tool_name == "EchoTool"
    assert tool_metas[0].byte_size > ts._get_max_output_bytes()
    # Legacy dump path is preserved and named in the clean cut note.
    dumps = list((Path(session.dir) / "tool_output").glob("*.txt"))
    assert len(dumps) == 1
    assert dumps[0].name in message
    assert isinstance(tr.return_value.output, str)
    assert "chars /" in tr.return_value.output
    assert "lines omitted" in tr.return_value.output

    # When `recall` IS callable without tool_search, the artifact marker IS shown.
    class _FirstClassRecall(CallableTool2[_EchoParams]):
        name: str = "recall"
        first_class: bool = True
        description: str = "Recall artifacts"
        params: type[_EchoParams] = _EchoParams

        async def __call__(self, params: _EchoParams) -> ToolReturnValue:
            return ToolOk(output="")

    session2 = _make_session(tmp_path, "toolset-artifacts-recall")
    runtime2 = SimpleNamespace(
        llm=SimpleNamespace(max_context_size=4096),
        read_only=False,
        session=session2,
    )
    ts2 = KimiToolset(runtime=runtime2)
    ts2.add(_FirstClassRecall())
    ts2.add(_EchoTool())
    tc2 = ToolCall(
        id="tc-artifact-2",
        function=ToolCall.FunctionBody(
            name="EchoTool",
            arguments='{"value": "' + large_output + '"}',
        ),
    )
    r2 = ts2.handle(tc2)
    tr2 = await r2 if isinstance(r2, asyncio.Task) else r2
    message2 = tr2.return_value.message
    assert "[Output truncated; full output saved to" in message2
    assert "recall(" in message2
    match = _ARTIFACT_RE.search(message2)
    assert match is not None
    store2 = get_artifact_store(session2)
    assert store2 is not None
    meta = store2.get_meta(match.group(0))
    assert meta is not None and meta.kind == "tool_output"
    assert f"{match.group(0)} durable_path=" not in message2
