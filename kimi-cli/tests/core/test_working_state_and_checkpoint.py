"""Phase 5 Part A tests: structured working state, evidence-linked compaction
validation, reason capture, and subagent constraint-ledger isolation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from kosong.chat_provider import TokenUsage
from kosong.message import Message, ToolCall
from kosong.tooling import CallableTool2, Tool
from pydantic import BaseModel

from kimi_cli.soul.compaction import SimpleCompaction
from kimi_cli.soul.compaction_ledger import CompactionLedger
from kimi_cli.soul.constraint_ledger import (
    ConstraintLedger,
    ScopedConstraintLedger,
)
from kimi_cli.soul.task_plan import AcceptanceCriteriaStore
from kimi_cli.soul.tool_pairing import balanced_cut_indices
from kimi_cli.soul.working_state import (
    WORKING_STATE_ANCHOR_HEADING,
    WorkingStateStore,
    bind_active_working_state,
    build_subagent_handoff,
    validate_compaction_summary,
)
from kimi_cli.session_state import TodoItemState
from kimi_cli.tools.reason import ToolCallReason
from kimi_cli.utils.tokens import count_tokens
from kimi_cli.wire.types import TextPart


# ---------------------------------------------------------------------------
# Working state store
# ---------------------------------------------------------------------------


def test_working_state_deterministic_updates_and_persistence(tmp_path: Path) -> None:
    store = WorkingStateStore(tmp_path / "ws")
    store.begin_turn("t1", goal="  Fix   the\nparser bug ")
    assert store.goal == "Fix the parser bug"

    criteria_store = AcceptanceCriteriaStore(tmp_path / "criteria")
    first = criteria_store.add_criterion(
        "Fix parser bug", linked_files=["pkg/parser.py"]
    )
    second = criteria_store.add_criterion("Add regression test")
    criteria_store.apply_passing_evidence(
        [{"command": "uv run pytest", "exit_code": 0, "passed": True}],
        eligible_ids=[first.id],
    )
    store.sync_acceptance_criteria(criteria_store)
    by_id = {item["id"]: item for item in store.acceptance_criteria}
    assert set(by_id) == {first.id, second.id}
    assert by_id[first.id]["satisfied"] is True
    assert by_id[first.id]["status"] == "verified"
    assert by_id[second.id]["satisfied"] is False

    ledger = ConstraintLedger(None)
    ledger.add("Always run syntax_check.py after editing Python files")
    store.sync_constraints(ledger)
    assert any(
        item["source"] == "constraint_ledger"
        and "syntax_check.py" in item["text"]
        for item in store.decisions_and_rejections
    )
    store.add_rejection("Rewrite the whole module", reason="too risky")
    assert any(
        item["kind"] == "rejected" and "Rewrite the whole module" in item["text"]
        for item in store.decisions_and_rejections
    )
    # Re-syncing the constraint ledger keeps explicit rejections and does not
    # duplicate ledger-derived entries.
    store.sync_constraints(ledger)
    assert len(
        [i for i in store.decisions_and_rejections if i["source"] == "constraint_ledger"]
    ) == 1
    assert any(i["kind"] == "rejected" for i in store.decisions_and_rejections)

    # Facts and hypotheses are strictly separated.
    store.record_hypothesis("Parser fails on CRLF input")
    store.record_fact("Parser rejects empty input", "pkg/parser.py:42")
    assert any("CRLF" in str(h) for h in store.hypotheses)
    assert not any("CRLF" in f["statement"] for f in store.facts_confirmed)
    assert not any("empty input" in str(h) for h in store.hypotheses)
    assert ("Parser rejects empty input", "pkg/parser.py:42") in store.facts
    store.confirm_hypothesis(
        "Parser fails on CRLF input", "uv run pytest tests/test_parser.py -> exit 0"
    )
    assert not store.hypotheses
    assert any(
        "CRLF" in f["statement"]
        and f["evidence_ref"] == "uv run pytest tests/test_parser.py -> exit 0"
        for f in store.facts_confirmed
    )

    # Changed files / checks / blockers / next action (with a real work_dir so
    # absolute paths normalize to relative keys).
    work_dir = tmp_path / "work"
    target = work_dir / "pkg" / "parser.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("x = 1\n", encoding="utf-8")
    store2 = WorkingStateStore(
        path=tmp_path / "ws2" / "working_state.json", work_dir=work_dir
    )
    store2.begin_turn("t2", goal="Fix parser")
    store2.record_edit(target, reason="fix parser typo")
    entry = store2.changed_files["pkg/parser.py"]
    assert entry["edits"] == 1
    assert entry["reason"] == "fix parser typo"
    assert entry["last_verified_ok"] is False
    assert entry["diff_artifact_id"] is None

    store2.record_edit(
        "pkg/parser.py",
        edits=1,
        reason="handle CRLF",
        diff_artifact_id="art_0123456789abcdef",
    )
    entry = store2.changed_files["pkg/parser.py"]
    assert entry["edits"] == 2
    assert entry["reason"] == "handle CRLF"
    assert entry["diff_artifact_id"] == "art_0123456789abcdef"

    store2.record_check(
        "uv run pytest tests/test_parser.py -q",
        1,
        passed=False,
        artifact_id="art_aaaaaaaaaaaaaaaa",
        tool="bash",
        covered_files=[target],
        file_versions=store2.file_versions(),
    )
    check = store2.checks[-1]
    assert check["cmd"] == "uv run pytest tests/test_parser.py -q"
    assert check["exit_code"] == 1
    assert check["passed"] is False
    assert check["artifact_id"] == "art_aaaaaaaaaaaaaaaa"
    assert check["ts"] > 0
    assert store2.changed_files["pkg/parser.py"]["last_verified_ok"] is False
    assert any(
        b["classification"] == "failing_check"
        and "tests/test_parser.py" in b["text"]
        for b in store2.blockers
    )

    store2.record_check(
        "uv run pytest tests/test_parser.py -q",
        0,
        passed=True,
        artifact_id="art_bbbbbbbbbbbbbbbb",
        tool="bash",
        covered_files=[target],
        file_versions=store2.file_versions(),
    )
    assert store2.changed_files["pkg/parser.py"]["last_verified_ok"] is True
    assert not any(
        b["classification"] == "failing_check" for b in store2.blockers
    )

    store2.record_blocker("Waiting on API key rotation", classification="external")
    assert any(b["classification"] == "external" for b in store2.blockers)

    store2.sync_next_action(
        [
            TodoItemState(title="Done item", status="done"),
            TodoItemState(title="Update parser", status="in_progress"),
            TodoItemState(title="Run tests", status="pending"),
        ]
    )
    assert store2.next_action == "Update parser"

    # Reload from disk: deterministic persisted state.
    reloaded = WorkingStateStore(
        path=tmp_path / "ws2" / "working_state.json", work_dir=work_dir
    )
    assert reloaded.goal == "Fix parser"
    assert reloaded.changed_files["pkg/parser.py"]["edits"] == 2
    assert reloaded.changed_files["pkg/parser.py"]["reason"] == "handle CRLF"
    assert reloaded.changed_files["pkg/parser.py"]["last_verified_ok"] is True
    assert reloaded.checks[-1]["cmd"] == "uv run pytest tests/test_parser.py -q"
    assert reloaded.checks[-1]["passed"] is True
    assert reloaded.next_action == "Update parser"
    assert any(b["classification"] == "external" for b in reloaded.blockers)


def test_render_compact_fits_450_tokens_and_separates_sections(tmp_path: Path) -> None:
    store = WorkingStateStore(tmp_path / "ws-render")
    store.begin_turn("t1", goal="Fix the parser bug across all input modes")
    store.record_fact("Parser rejects empty input", "pkg/parser.py:42")
    store.record_hypothesis("Parser mishandles CRLF endings")
    store.add_decision("Chose incremental parser fix", kind="decision")
    store.add_rejection("Full rewrite", reason="risky")
    store.record_edit("pkg/parser.py", reason="fix CRLF handling")
    store.record_check(
        "uv run pytest tests/test_parser.py -q",
        0,
        passed=True,
        artifact_id="art_0123456789abcdef",
    )
    store.sync_next_action([TodoItemState(title="Run full suite", status="in_progress")])

    rendered = store.render_compact(max_tokens=450)
    assert rendered
    assert count_tokens(rendered) <= 450
    assert "Goal: Fix the parser bug" in rendered
    assert "Next action: Run full suite" in rendered
    assert "Facts confirmed:" in rendered
    assert "Hypotheses (unverified):" in rendered
    assert "Decisions & rejections:" in rendered
    assert "Changed files:" in rendered
    assert "Checks:" in rendered
    assert "pkg/parser.py" in rendered
    assert "CRLF" in rendered

    # Heavy state is deterministically trimmed to the requested token budget.
    huge = WorkingStateStore(tmp_path / "ws-huge")
    huge.begin_turn("t1", goal=("very long goal " * 120))
    for i in range(60):
        huge.record_fact(f"fact number {i} " + ("detail " * 20), f"file_{i}.py:1")
        huge.record_hypothesis(f"hypothesis number {i} " + ("maybe " * 20))
        huge.record_edit(f"src/file_{i}.py", reason="reason " * 10)
        huge.record_check(f"pytest tests/test_{i}.py -q", 0, passed=True)
    compact = huge.render_compact(max_tokens=450)
    assert count_tokens(compact) <= 450
    assert compact.startswith("## Working State")


def test_compaction_validator_appends_anchor_only_when_evidence_missing(
    tmp_path: Path,
) -> None:
    store = WorkingStateStore(tmp_path / "ws-validate")
    store.begin_turn("turn-1", goal="Fix the parser")
    criteria = AcceptanceCriteriaStore(tmp_path / "criteria-validate")
    criterion = criteria.add_criterion("Parser handles CRLF input")
    store.sync_acceptance_criteria(criteria)
    store.record_edit("pkg/parser.py", reason="fix CRLF")
    store.record_check(
        "uv run pytest tests/test_parser.py -q",
        1,
        passed=False,
        artifact_id="art_0123456789abcdef",
    )

    omitted = (
        "## Decisions & Conclusions\n"
        "We chose an incremental parser fix.\n"
        "## Verification Status\n"
        "Looks good so far."
    )
    augmented = validate_compaction_summary(omitted, store)
    assert augmented.startswith(omitted)
    assert WORKING_STATE_ANCHOR_HEADING in augmented
    assert "pkg/parser.py" in augmented
    assert "uv run pytest tests/test_parser.py -q" in augmented
    assert "exit 1" in augmented
    assert criterion.id in augmented
    # Deterministic and idempotent: a second pass never duplicates the anchor.
    assert validate_compaction_summary(augmented, store) == augmented

    complete = (
        "## Decisions & Conclusions\n"
        "We edited pkg/parser.py with an incremental fix.\n"
        "## Verification Status\n"
        "`uv run pytest tests/test_parser.py -q` -> exit 1 (failed). "
        f"Acceptance criterion {criterion.id}: Parser handles CRLF input remains open."
    )
    assert validate_compaction_summary(complete, store) == complete

    # Failure isolation: a broken working_state never breaks validation.
    assert (
        validate_compaction_summary(omitted, object())
        == omitted
    )


# ---------------------------------------------------------------------------
# Compaction pipeline integration: anchor appended + ledger/pairing preserved
# ---------------------------------------------------------------------------


class _Stream:
    def __init__(self, parts: Sequence[object], usage: TokenUsage | None = None) -> None:
        self._parts = list(parts)
        self._usage = usage

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._parts:
            raise StopAsyncIteration
        return self._parts.pop(0)

    @property
    def id(self) -> str:
        return "phase5-compaction-fake"

    @property
    def usage(self) -> TokenUsage | None:
        return self._usage


class _FakeProvider:
    name = "phase5-fake-provider"

    def __init__(self, parts: Sequence[object]) -> None:
        self._parts = list(parts)
        self.calls: list[dict[str, Any]] = []

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def thinking_effort(self):
        return None

    async def generate(self, system_prompt, tools, history):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "tools": list(tools),
                "history": list(history),
            }
        )
        return _Stream(self._parts)

    def with_thinking(self, effort):
        return self


class _FakeLLM:
    def __init__(self, provider: _FakeProvider, max_context_size: int = 200_000) -> None:
        self.chat_provider = provider
        self.max_context_size = max_context_size
        self.model_config = None
        self.capabilities = set()

    @property
    def model_name(self) -> str:
        return self.chat_provider.model_name


async def test_compaction_appends_anchor_and_preserves_ledger_and_pairing(
    tmp_path: Path,
) -> None:
    store = WorkingStateStore(tmp_path / "ws-compact")
    store.begin_turn("turn-compact", goal="Fix parser")
    criteria = AcceptanceCriteriaStore(tmp_path / "criteria-compact")
    criterion = criteria.add_criterion("Parser handles CRLF")
    store.sync_acceptance_criteria(criteria)
    store.record_edit("pkg/parser.py", reason="fix CRLF")
    store.record_check("uv run pytest tests/test_parser.py -q", 0, passed=True)

    call = ToolCall(
        id="c1",
        function=ToolCall.FunctionBody(name="read", arguments='{"file_path":"a.py"}'),
    )
    messages = [
        Message(role="system", content=[TextPart(text="system note")]),
        Message(role="user", content=[TextPart(text="old question " * 80)]),
        Message(role="assistant", content=[TextPart(text="old answer " * 80)]),
        Message(role="user", content=[TextPart(text="more old question " * 80)]),
        Message(
            role="assistant",
            content=[TextPart(text="calling read " * 80)],
            tool_calls=[call],
        ),
        Message(
            role="tool",
            content=[TextPart(text="tool result " * 80)],
            tool_call_id="c1",
        ),
        Message(role="user", content=[TextPart(text="latest question")]),
        Message(role="assistant", content=[TextPart(text="latest answer")]),
    ]
    # Sanity: the chosen cut region keeps the call/result pair balanced.
    assert 6 in balanced_cut_indices(messages)
    assert 5 not in balanced_cut_indices(messages)

    provider = _FakeProvider([TextPart(text="Tiny summary.")])
    llm = _FakeLLM(provider)
    ledger = CompactionLedger(tmp_path / "compaction_ledger.jsonl")

    result = await SimpleCompaction(max_preserved_messages=2).compact(
        messages,
        llm,  # type: ignore[arg-type]
        ledger=ledger,
        working_state=store,
    )
    assert result.compaction_id
    summary_text = result.messages[0].extract_text(" ")
    assert "Tiny summary." in summary_text
    assert WORKING_STATE_ANCHOR_HEADING in summary_text
    assert "pkg/parser.py" in summary_text
    assert "uv run pytest tests/test_parser.py -q" in summary_text
    assert "exit 0" in summary_text
    assert criterion.id in summary_text

    # Compaction ledger stays intact and finalized.
    latest = ledger.latest()
    assert latest is not None
    assert latest.compaction_id == result.compaction_id
    assert latest.error is None
    assert latest.shrank is True

    # Balanced tool-pair invariant: no assistant tool-call message is kept
    # without its paired tool result (and no orphan tool result starts the tail).
    result_msgs = list(result.messages)
    assert result_msgs[1].role == "system"
    assert result_msgs[-2].role == "user"
    assert result_msgs[-1].role == "assistant"
    assert all(msg.role != "tool" for msg in result_msgs[1:])
    # The compacted call/result pair never leaks into the preserved tail.
    assert all(
        not (msg.tool_calls or msg.role == "tool") for msg in result_msgs[1:]
    )


# ---------------------------------------------------------------------------
# Reason tool captures real justification and updates working state
# ---------------------------------------------------------------------------


class _WriteParams(BaseModel):
    file_path: str
    content: str = ""
    justification: str | None = None
    reason: str | None = None


class _EditParams(BaseModel):
    file_path: str
    justification: str | None = None
    reason: str | None = None


class _MockWriteTool(CallableTool2[_WriteParams]):
    name: str = "write"
    description: str = "write"
    params: type[_WriteParams] = _WriteParams

    async def __call__(self, params: _WriteParams) -> Any:
        return None


class _MockEditTool(CallableTool2[_EditParams]):
    name: str = "edit"
    description: str = "edit"
    params: type[_EditParams] = _EditParams

    async def __call__(self, params: _EditParams) -> Any:
        return None


def test_reason_tool_records_real_justification_and_updates_working_state(
    tmp_path: Path,
) -> None:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    target = work_dir / "pkg" / "parser.py"
    target.parent.mkdir(parents=True)
    target.write_text("x = 1\n", encoding="utf-8")

    store = WorkingStateStore(
        path=tmp_path / "ws-reason" / "working_state.json", work_dir=work_dir
    )
    tracker = ToolCallReason()

    write_tool = _MockWriteTool()
    edit_tool = _MockEditTool()
    tracker.add_tool_call_reason(
        _WriteParams(
            file_path=str(target),
            justification="Create parser module to handle CRLF input",
        ),
        write_tool,
        working_state=store,
    )
    tracker.add_tool_call_reason(
        _EditParams(
            file_path=str(target),
            reason="Fix off-by-one in line handling",
        ),
        edit_tool,
        working_state=store,
    )

    abs_path = str(target.resolve())
    # Backward-compatible tool-name records remain intact.
    assert tracker._records[abs_path] == ["write", "edit"]
    assert tracker.reasons_for(str(target)) == [
        "Create parser module to handle CRLF input",
        "Fix off-by-one in line handling",
    ]
    assert tracker.last_reason(str(target)) == "Fix off-by-one in line handling"
    formatted = tracker.formatted_print([str(target)])
    assert "(write, edit)" in formatted
    assert "Fix off-by-one in line handling" in formatted
    markdown = tracker.to_markdown(cwd=work_dir)
    assert "parser.py" in markdown.replace("\\", "/")
    assert "Fix off-by-one in line handling" in markdown

    # WorkingStateStore changed_files reason was updated deterministically.
    assert store.changed_files["pkg/parser.py"]["reason"] == (
        "Fix off-by-one in line handling"
    )

    # Active working-state binding also works without an explicit store arg.
    tracker2 = ToolCallReason()
    with bind_active_working_state(store):
        tracker2.add_tool_call_reason(
            _EditParams(
                file_path=str(target),
                justification="Tighten error handling",
            ),
            edit_tool,
        )
    assert tracker2.last_reason(str(target)) == "Tighten error handling"
    assert store.changed_files["pkg/parser.py"]["reason"] == "Tighten error handling"

    # Empty justification/reason still records the call without crashing.
    tracker3 = ToolCallReason()
    tracker3.add_tool_call_reason(_EditParams(file_path=str(target)), edit_tool)
    assert tracker3.last_reason(str(target)) == ""
    assert len(tracker3) == 1


# ---------------------------------------------------------------------------
# Subagent branch isolation: copy-on-write constraint ledger + scoped state
# ---------------------------------------------------------------------------


def test_subagent_local_constraint_does_not_mutate_parent_ledger(
    runtime: Any, session: Any
) -> None:
    parent = ConstraintLedger.for_session(Path(session.dir))
    parent_entry = parent.add(
        "Always run uv run tools/syntax_check.py", kind="constraint"
    )

    runtime.constraint_ledger = parent
    child = runtime.copy_for_subagent(agent_id="subiso1", subagent_type="coder")
    child_ledger = child.constraint_ledger

    assert child_ledger is not parent
    assert isinstance(child_ledger, ConstraintLedger)
    assert isinstance(child_ledger, ScopedConstraintLedger)
    assert child_ledger.parent_ledger is parent

    # Inherited parent constraints are visible read-only.
    assert any(e.id == parent_entry.id for e in child_ledger.active_entries())
    inherited_render = child_ledger.render_for_prompt(max_tokens=500)
    assert "syntax_check.py" in inherited_render

    # Writes go to the child's own subagent directory only.
    local_entry = child_ledger.add(
        "Use the local formatter in this branch", kind="constraint"
    )
    assert local_entry.id in {e.id for e in child_ledger.active_entries()}

    # Parent live ledger is untouched (in-memory and on disk).
    parent_active = parent.active_entries()
    assert [e.id for e in parent_active] == [parent_entry.id]
    assert all("local formatter" not in e.text for e in parent_active)
    parent_path = parent.path
    assert parent_path is not None
    parent_disk = parent_path.read_text(encoding="utf-8")
    assert "local formatter" not in parent_disk

    # Local constraint persisted in the subagent directory, reloadable later.
    assert child_ledger.path is not None
    child_ledger_path = Path(child_ledger.path)
    assert "subagents" in child_ledger_path.as_posix()
    assert "subiso1" in child_ledger_path.as_posix()
    assert child_ledger_path.is_file()
    assert "local formatter" in child_ledger_path.read_text(encoding="utf-8")
    reloaded_child = ScopedConstraintLedger.for_subagent(
        parent, child_ledger_path.parent.parent
    )
    assert any("local formatter" in e.text for e in reloaded_child.local_entries())
    assert any(e.id == parent_entry.id for e in reloaded_child.active_entries())

    # Closing or superseding an inherited parent entry cannot mutate the parent.
    assert child_ledger.close(parent_entry.id) is False
    replacement = child_ledger.supersede(parent_entry.id, "Local replacement rule")
    assert replacement is not None
    assert parent.get(parent_entry.id) is not None
    assert parent.get(parent_entry.id).status == "active"

    # Scoped child working state lives under the subagent directory.
    child_ws = child.working_state_store
    assert isinstance(child_ws, WorkingStateStore)
    assert child_ws.path is not None
    assert "subagents" in child_ws.path.as_posix()
    assert "subiso1" in child_ws.path.as_posix()
    assert child_ws.path.name == "working_state.json"
    # Shared session artifact store is available to the child for reports.
    assert child.artifact_store is not None

    # Structured handoff summary includes scoped changes/checks + local rules.
    from types import SimpleNamespace

    child_ws.begin_turn("sub-turn", goal="Apply branch-local fix")
    child_ws.record_edit("pkg/branch.py", reason="branch-local fix")
    child_ws.record_check("pytest -q tests/test_branch.py", 0, passed=True)
    handoff = build_subagent_handoff(SimpleNamespace(runtime=child), child)
    assert handoff is not None
    assert "## Subagent Handoff" in handoff
    assert "pkg/branch.py" in handoff
    assert "pytest -q tests/test_branch.py" in handoff
    assert "local formatter" in handoff


# ---------------------------------------------------------------------------
# Phase 5 B5: task-level filesystem checkpoints & rollback
# ---------------------------------------------------------------------------


def test_fs_checkpoint_restores_modified_and_removes_created_files(tmp_path: Path) -> None:
    import asyncio

    from kimi_cli.soul.fs_checkpoint import FsCheckpointStore

    work = tmp_path / "work"
    work.mkdir()
    existing = work / "pkg" / "mod.py"
    existing.parent.mkdir(parents=True)
    original = b"def parse(text):\n    return text  # original bytes\r\n"
    existing.write_bytes(original)
    created = work / "pkg" / "new_file.py"

    store = FsCheckpointStore(tmp_path / "session", work_dir=work)
    cp = store.create_checkpoint(label="turn-1")
    manifest = store._read_manifest(cp)
    assert manifest is not None and manifest["files"] == {}  # zero copies before edits

    # First edit records the pre-edit bytes; edits to new files record existed=False.
    assert store.record_pre_edit(existing) == [cp]
    existing.write_bytes(b"def parse(text):\n    return text or ''\n")
    assert store.record_pre_edit(created) == [cp]
    created.write_bytes(b"new content\n")
    # Recording the same file twice into the same checkpoint is a no-op.
    assert store.record_pre_edit(existing) == []

    manifest = store._read_manifest(cp)
    assert manifest is not None
    entry_existing = manifest["files"]["pkg/mod.py"]
    assert entry_existing["existed"] is True
    assert entry_existing["hash"]
    entry_created = manifest["files"]["pkg/new_file.py"]
    assert entry_created["existed"] is False

    report = asyncio.run(store.restore_checkpoint(cp))
    assert report.ok, report.errors
    assert report.restored == ["pkg/mod.py"]
    assert report.removed == ["pkg/new_file.py"]
    assert report.verified == 1
    assert existing.read_bytes() == original
    assert not created.exists()

    # Restoring via integer / latest also resolves.
    report_latest = asyncio.run(store.restore_checkpoint(None))
    assert report_latest.checkpoint_id == cp and report_latest.ok


def test_fs_checkpoint_multiple_checkpoints_and_persistence(tmp_path: Path) -> None:
    import asyncio

    from kimi_cli.soul.fs_checkpoint import FsCheckpointStore, validate_checkpoint_store

    work = tmp_path / "work"
    work.mkdir()
    target = work / "a.txt"
    target.write_text("v0\n", encoding="utf-8")

    session_dir = tmp_path / "session"
    store = FsCheckpointStore(session_dir, work_dir=work)
    cp1 = store.create_checkpoint(label="cp1")
    store.record_pre_edit(target)
    target.write_text("v1\n", encoding="utf-8")
    cp2 = store.create_checkpoint(label="cp2")
    # Recording now records pre-edit state v1 into cp2 only (cp1 already tracked it).
    assert store.record_pre_edit(target) == [cp2]
    target.write_text("v2\n", encoding="utf-8")

    # Restart: a fresh store reads the persisted manifests and validates blobs.
    resumed = FsCheckpointStore(session_dir, work_dir=work)
    ids = [info.checkpoint_id for info in resumed.list_checkpoints()]
    assert ids == [cp1, cp2]
    assert validate_checkpoint_store(session_dir) == [cp1, cp2]

    r2 = asyncio.run(resumed.restore_checkpoint(cp2))
    assert r2.ok and target.read_text(encoding="utf-8") == "v1\n"
    r1 = asyncio.run(resumed.restore_checkpoint(cp1))
    assert r1.ok and target.read_text(encoding="utf-8") == "v0\n"


@pytest.mark.asyncio
async def test_write_tool_records_pre_edit_into_active_checkpoint(
    runtime: Any, session: Any
) -> None:
    from kimi_cli.soul.fs_checkpoint import get_fs_checkpoint_store
    from kimi_cli.tools.file.write import Params as WriteParams
    from kimi_cli.tools.file.write import WriteFile

    work = Path(str(session.work_dir))
    target = work / "existing.txt"
    original = b"original-bytes\n"
    target.write_bytes(original)
    created = work / "created.txt"

    store = get_fs_checkpoint_store(session)
    assert store is not None
    cp = store.create_checkpoint(label="turn-write")

    from tests.conftest import tool_call_context

    tool = WriteFile(runtime, runtime.approval, session)
    with tool_call_context("write"):
        res_existing = await tool(
            WriteParams(file_path=str(target), content="modified\n", connect=False)
        )
        assert not res_existing.is_error, res_existing.message
        res_created = await tool(
            WriteParams(file_path=str(created), content="brand new\n", connect=False)
        )
        assert not res_created.is_error, res_created.message
    assert target.read_text(encoding="utf-8") == "modified\n"
    assert created.read_text(encoding="utf-8") == "brand new\n"

    manifest = store._read_manifest(cp)
    assert manifest is not None
    assert manifest["files"]["existing.txt"]["existed"] is True
    assert manifest["files"]["created.txt"]["existed"] is False

    report = await store.restore_checkpoint(cp)
    assert report.ok, report.errors
    assert target.read_bytes() == original
    assert not created.exists()


@pytest.mark.asyncio
async def test_dmail_restore_filesystem_calls_fs_restore_and_context_revert(
    runtime: Any, session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kimi_cli.soul import kimisoul as kimisoul_module
    from kimi_cli.soul.context import Context
    from kimi_cli.soul.denwarenji import DMail
    from kimi_cli.soul.fs_checkpoint import record_pre_edit_for_session
    from kimi_cli.soul.kimisoul import KimiSoul
    from kimi_cli.soul.toolset import KimiToolset
    from kimi_cli.soul.agent import Agent

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    work = Path(str(session.work_dir))
    target = work / "dmail_target.txt"
    target.write_text("before-checkpoint\n", encoding="utf-8")

    agent = Agent(
        name="DMail Test Agent",
        system_prompt="Base instructions.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    context = Context(file_backend=tmp_path / "context.jsonl")
    soul = KimiSoul(agent, context=context)
    try:
        await soul.context.append_message(Message(role="user", content="before dmail"))
        await soul.context.checkpoint(add_user_message=False)  # context checkpoint 0
        store = soul.fs_checkpoint_store
        assert store is not None
        fs_cp = store.create_checkpoint(checkpoint_id=0, label="dmail-cp")

        record_pre_edit_for_session(session, target)
        target.write_text("after-checkpoint\n", encoding="utf-8")
        await soul.context.append_message(
            Message(role="assistant", content="after dmail work")
        )
        assert len(soul.context.history) == 2

        denwa = runtime.denwa_renji
        denwa.set_n_checkpoints(1)
        denwa.send_dmail(
            DMail(
                message="Roll back the bad change",
                checkpoint_id=0,
                restore_filesystem=True,
            )
        )
        report = await soul.handle_pending_dmail()
        assert report is not None
        assert report.checkpoint_id == fs_cp
        assert report.ok, report.errors
        # Filesystem restored byte-for-byte and context reverted to checkpoint.
        assert target.read_text(encoding="utf-8") == "before-checkpoint\n"
        texts = [msg.extract_text(" ") for msg in soul.context.history]
        assert any("before dmail" in t for t in texts)
        assert not any("after dmail" in t for t in texts)
        assert any("D-Mail from your future self" in t for t in texts)

        # A D-Mail without restore_filesystem leaves files untouched.
        target.write_text("changed-again\n", encoding="utf-8")
        await soul.context.checkpoint(add_user_message=False)  # context checkpoint 1
        denwa.set_n_checkpoints(2)
        denwa.send_dmail(
            DMail(message="context only", checkpoint_id=1, restore_filesystem=False)
        )
        report2 = await soul.handle_pending_dmail()
        assert report2 is None
        assert target.read_text(encoding="utf-8") == "changed-again\n"
    finally:
        await soul.close()


@pytest.mark.asyncio
async def test_rollback_slash_command_restores_checkpoint(
    runtime: Any, session: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import kimi_cli.soul.slash as soul_slash
    from kimi_cli.soul import kimisoul as kimisoul_module
    from kimi_cli.soul.agent import Agent
    from kimi_cli.soul.context import Context
    from kimi_cli.soul.fs_checkpoint import record_pre_edit_for_session
    from kimi_cli.soul.kimisoul import KimiSoul
    from kimi_cli.soul.toolset import KimiToolset

    monkeypatch.setattr(kimisoul_module, "wire_send", lambda _msg: None)
    sent: list[Any] = []
    monkeypatch.setattr(soul_slash, "wire_send", sent.append)

    work = Path(str(session.work_dir))
    target = work / "rollback_target.txt"
    target.write_text("v0\n", encoding="utf-8")

    agent = Agent(
        name="Rollback Test Agent",
        system_prompt="Base instructions.",
        toolset=KimiToolset(),
        runtime=runtime,
    )
    context = Context(file_backend=tmp_path / "context.jsonl")
    soul = KimiSoul(agent, context=context)
    try:
        store = soul.fs_checkpoint_store
        assert store is not None
        cp = store.create_checkpoint(label="rollback-test")
        record_pre_edit_for_session(session, target)
        target.write_text("v1\n", encoding="utf-8")

        command = soul_slash.find_command("rollback")
        assert command is not None
        await command(soul, cp)
        assert target.read_text(encoding="utf-8") == "v0\n"
        text = "\n".join(str(getattr(m, "text", "")) for m in sent)
        assert "Rollback to checkpoint" in text
        assert cp in text

        sent.clear()
        await command(soul, "--list")
        list_text = "\n".join(str(getattr(m, "text", "")) for m in sent)
        assert cp in list_text and "rollback-test" in list_text
    finally:
        await soul.close()
