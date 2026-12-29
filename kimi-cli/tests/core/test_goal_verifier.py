"""Tests for the independent read-only goal verifier (Option D)."""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from kimi_cli.soul import goal_verifier
from kimi_cli.soul.goal_verifier import (
    MAX_VERIFIER_ROUNDS,
    VerifierGap,
    VerifierResult,
    build_verifier_prompt,
    format_verifier_feedback,
    parse_verifier_output,
    run_readonly_goal_verifier,
    verify_gap_citations,
)


def test_max_rounds_constant() -> None:
    assert MAX_VERIFIER_ROUNDS == 2


def test_build_verifier_prompt_sections_and_truncation() -> None:
    prompt = build_verifier_prompt(
        "Fix the bug in src/a.py",
        git_diff="+" + ("x" * 40_000),
        changed_files=["src/a.py", "tests/test_a.py"],
        evidence_summary="pytest tests/test_a.py (exit 0)\nunfinished todo: docs",
        final_answer_claims="Updated src/a.py; all tests pass",
    )
    assert "read-only" in prompt.lower()
    assert "independent" in prompt.lower()
    assert "Original User Goal" in prompt
    assert "Fix the bug in src/a.py" in prompt
    assert "Changed Files" in prompt
    assert "src/a.py" in prompt
    assert "tests/test_a.py" in prompt
    assert "Git Diff" in prompt
    assert "truncated" in prompt
    assert len(prompt) < 40_000
    assert "Objective Tool Evidence Summary" in prompt
    assert "pytest tests/test_a.py (exit 0)" in prompt
    assert (
        "ASSISTANT CLAIMS TO VERIFY (untrusted — verify against workspace files "
        "using read-only tools)"
    ) in prompt
    assert "Updated src/a.py; all tests pass" in prompt
    assert '"verdict": "PASS" | "NEEDS_FIX" | "INSUFFICIENT_EVIDENCE"' in prompt
    assert '"gaps"' in prompt
    assert "Never invent files or line numbers" in prompt


def test_build_verifier_prompt_without_claims() -> None:
    prompt = build_verifier_prompt("Do the thing", changed_files=[])
    assert "ASSISTANT CLAIMS TO VERIFY" not in prompt
    assert "no diff provided" in prompt
    assert "(none)" in prompt


def test_parse_verifier_output_direct_and_lowercase() -> None:
    result = parse_verifier_output(
        '{"verdict":"pass","summary":"Looks good","gaps":[]}'
    )
    assert result.verdict == "PASS"
    assert result.summary == "Looks good"
    assert result.gaps == []
    assert result.error == ""
    assert result.rounds_used == 1


def test_parse_verifier_output_fenced_and_path_line_split() -> None:
    raw = (
        "Here is the verification:\n"
        "```json\n"
        '{"verdict":"needs_fix","summary":"Missing edge case",'
        '"gaps":[{"issue":"No null check","path":"src/a.py:42",'
        '"requirement":"handle null","suggested_fix":"Add guard"}]}\n'
        "```\n"
    )
    result = parse_verifier_output(raw)
    assert result.verdict == "NEEDS_FIX"
    assert len(result.gaps) == 1
    gap = result.gaps[0]
    assert gap.path == "src/a.py"
    assert gap.line == 42
    assert gap.issue == "No null check"
    assert gap.requirement == "handle null"
    assert gap.suggested_fix == "Add guard"
    assert gap.citation_verified is None


def test_parse_verifier_output_prose_with_braces() -> None:
    raw = 'Note {not json} before: {"verdict": "INSUFFICIENT_EVIDENCE", "summary": "dunno", "gaps": []} done'
    result = parse_verifier_output(raw)
    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.summary == "dunno"


def test_parse_verifier_output_prefers_last_valid_json_verdict() -> None:
    raw = (
        'Example schema (do not use): {"verdict": "PASS", "summary": "example", '
        '"gaps": []}\n\n'
        "Real verdict after inspecting the diff:\n"
        '{"verdict": "NEEDS_FIX", "summary": "Real gap", '
        '"gaps": [{"issue": "missing guard", "path": "src/a.py", "line": 7}]}'
    )
    result = parse_verifier_output(raw)
    assert result.verdict == "NEEDS_FIX"
    assert result.summary == "Real gap"
    assert len(result.gaps) == 1
    assert result.gaps[0].issue == "missing guard"
    assert result.gaps[0].path == "src/a.py"
    assert result.gaps[0].line == 7


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not json at all",
        '{"verdict": "MAYBE", "summary": "?"}',
        '{"summary": "missing verdict"}',
        "[1, 2, 3]",
    ],
)
def test_parse_verifier_output_never_defaults_to_pass(raw: str) -> None:
    result = parse_verifier_output(raw)
    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.summary == "Verifier returned unparseable output"
    assert result.error == "invalid_json"
    assert len(result.raw_output) <= 2000


def test_verifier_result_helpers() -> None:
    result = VerifierResult(
        verdict="NEEDS_FIX",
        summary="summary text",
        gaps=[
            VerifierGap(issue="verified", path="a.py", line=1, citation_verified=True),
            VerifierGap(issue="pure requirement", requirement="r"),
            VerifierGap(
                issue="bad citation",
                path="missing.py",
                line=2,
                citation_verified=False,
                citation_note="file not found in workspace",
            ),
        ],
        unverified_citations=1,
    )
    assert [g.issue for g in result.substantive_gaps] == [
        "verified",
        "pure requirement",
    ]
    data = result.to_dict()
    assert data["verdict"] == "NEEDS_FIX"
    assert len(data["gaps"]) == 3
    assert data["unverified_citations"] == 1
    rendered = result.render()
    assert "NEEDS_FIX" in rendered
    assert "summary text" in rendered
    assert "bad citation" in rendered


def test_verify_gap_citations(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "exists.py").write_text("one\ntwo\nthree\n", encoding="utf-8")
    result = VerifierResult(
        verdict="NEEDS_FIX",
        gaps=[
            VerifierGap(issue="ok", path="src/exists.py", line=2),
            VerifierGap(issue="web", path="./src/exists.py"),
            VerifierGap(issue="inline", path="src/exists.py:3"),
            VerifierGap(issue="missing", path="src/missing.py", line=1),
            VerifierGap(issue="high line", path="src/exists.py", line=99),
            VerifierGap(issue="zero line", path="src/exists.py", line=0),
            VerifierGap(issue="escape", path="../outside.py"),
            VerifierGap(issue="pure requirement"),
        ],
    )
    verify_gap_citations(result, tmp_path)
    by_issue = {gap.issue: gap for gap in result.gaps}
    assert by_issue["ok"].citation_verified is True
    assert by_issue["ok"].citation_note == ""
    assert by_issue["web"].citation_verified is True
    assert by_issue["inline"].path == "src/exists.py"
    assert by_issue["inline"].line == 3
    assert by_issue["inline"].citation_verified is True
    assert by_issue["missing"].citation_verified is False
    assert by_issue["missing"].citation_note == "file not found in workspace"
    assert by_issue["high line"].citation_verified is False
    assert "out of range (file has 3 lines)" in by_issue["high line"].citation_note
    assert by_issue["zero line"].citation_verified is False
    assert by_issue["escape"].citation_verified is False
    assert by_issue["escape"].citation_note == "path outside workspace"
    assert by_issue["pure requirement"].citation_verified is None
    assert result.unverified_citations == 4

    # No work_dir -> citations stay unvalidated (None).
    untouched = parse_verifier_output(
        '{"verdict":"NEEDS_FIX","summary":"s","gaps":[{"issue":"x","path":"a.py","line":1}]}'
    )
    verify_gap_citations(untouched, None)
    assert untouched.gaps[0].citation_verified is None
    assert untouched.unverified_citations == 0


def test_format_verifier_feedback() -> None:
    result = VerifierResult(
        verdict="NEEDS_FIX",
        summary="Two issues found",
        gaps=[
            VerifierGap(
                issue="Missing null check",
                path="src/a.py",
                line=10,
                requirement="handle null",
                suggested_fix="Add guard",
                citation_verified=True,
            ),
            VerifierGap(
                issue="Invented problem",
                path="src/hallucinated.py",
                line=3,
                citation_verified=False,
                citation_note="file not found in workspace",
            ),
        ],
        unverified_citations=1,
    )
    text = format_verifier_feedback(result, round_num=1, max_rounds=2)
    assert text.startswith("[goal-verifier]")
    assert "NEEDS_FIX" in text
    assert "Two issues found" in text
    assert "src/a.py:10" in text
    assert "Missing null check" in text
    assert "Ignored unverified citations" in text
    assert "src/hallucinated.py" in text
    assert "file not found in workspace" in text


def test_run_readonly_goal_verifier_without_session() -> None:
    result = asyncio.run(run_readonly_goal_verifier("goal", parent_session=None))
    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.error == "no_session"
    assert result.summary == "No parent session for verifier"


class _FakeSystemPromptType:
    Reader = "Reader"


def _install_fake_kimix(monkeypatch: pytest.MonkeyPatch, prompt_async: Any, close_calls: list[Any]) -> None:
    kimix_mod = types.ModuleType("kimix")
    kimix_mod.__path__ = []  # type: ignore[attr-defined]
    base_mod = types.ModuleType("kimix.base")
    base_mod._default_agent_file_dir = Path("/tmp/agents")  # type: ignore[attr-defined]
    utils_mod = types.ModuleType("kimix.utils")
    sp_mod = types.ModuleType("kimix.utils.system_prompt")
    sp_mod.SystemPromptType = _FakeSystemPromptType  # type: ignore[attr-defined]
    utils_mod.prompt_async = prompt_async  # type: ignore[attr-defined]

    async def _close(session: Any) -> None:
        close_calls.append(session)

    utils_mod.close_session_async = _close  # type: ignore[attr-defined]
    kimix_mod.base = base_mod  # type: ignore[attr-defined]
    kimix_mod.utils = utils_mod  # type: ignore[attr-defined]
    utils_mod.system_prompt = sp_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kimix", kimix_mod)
    monkeypatch.setitem(sys.modules, "kimix.base", base_mod)
    monkeypatch.setitem(sys.modules, "kimix.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "kimix.utils.system_prompt", sp_mod)


def test_run_readonly_goal_verifier_success_and_git_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from kimi_cli.tools import swarm

    (tmp_path / "a.py").write_text("one\ntwo\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def fake_collect(work_dir: Any) -> tuple[list[str], dict[str, str]]:
        captured["collect_dir"] = work_dir
        return ["a.py"], {"a.py": "@@ -0,0 +1 @@\n+print('hi')\n"}

    async def fake_resolve(task: Any, agent: Any, parent: Any, **kwargs: Any) -> Any:
        captured["resolve_kwargs"] = kwargs
        return object(), "sid", task.prompt

    async def fake_prompt_async(**kwargs: Any) -> None:
        captured["prompt"] = kwargs["prompt_str"]
        captured["prompt_kwargs"] = kwargs
        output = kwargs["output_function"]
        output(
            '{"verdict":"NEEDS_FIX","summary":"found gap","gaps":'
            '[{"issue":"bad","path":"a.py","line":1}]}',
            None,
        )

    close_calls: list[Any] = []
    _install_fake_kimix(monkeypatch, fake_prompt_async, close_calls)
    monkeypatch.setattr(goal_verifier, "collect_git_review_inputs", fake_collect)
    monkeypatch.setattr(swarm, "_resolve_subagent_session", fake_resolve)
    monkeypatch.setattr(swarm, "_mark_session_read_only", lambda session: None)

    result = asyncio.run(
        run_readonly_goal_verifier(
            "Fix a.py",
            parent_session=object(),
            work_dir=tmp_path,
            evidence_summary="no tests run",
        )
    )
    assert result.verdict == "NEEDS_FIX"
    assert result.summary == "found gap"
    assert result.gaps[0].citation_verified is True
    assert captured["collect_dir"] == tmp_path
    assert "### a.py" in captured["prompt"]
    assert "print('hi')" in captured["prompt"]
    assert "- a.py" in captured["prompt"]
    assert captured["resolve_kwargs"]["agent_type_override"] is _FakeSystemPromptType.Reader
    assert str(captured["resolve_kwargs"]["agent_file_override"]).endswith(
        goal_verifier.SPECIALIST_AGENT_FILE
    )
    assert captured["prompt_kwargs"]["info_print"] is False
    assert captured["prompt_kwargs"]["merge_wire_messages"] is True
    assert captured["prompt_kwargs"]["format_output"] is True
    assert len(close_calls) == 1


def test_run_readonly_goal_verifier_failure_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimi_cli.tools import swarm

    async def fake_resolve(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(swarm, "_resolve_subagent_session", fake_resolve)

    result = asyncio.run(
        run_readonly_goal_verifier("goal", parent_session=object())
    )
    assert result.verdict == "INSUFFICIENT_EVIDENCE"
    assert result.error == "RuntimeError"
    assert "boom" in result.summary


def test_run_readonly_goal_verifier_ignores_thinking_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kimix.ui.printing import MessageType
    from kimi_cli.tools import swarm

    final_json = (
        '{"verdict":"NEEDS_FIX","summary":"final answer","gaps":'
        '[{"issue":"missing check","path":"a.py","line":1}]}'
    )

    async def fake_resolve(*args: Any, **kwargs: Any) -> Any:
        return object(), "sid", "prompt"

    async def fake_prompt_async(**kwargs: Any) -> None:
        output = kwargs["output_function"]
        output(
            '{"verdict":"PASS","summary":"draft in reasoning","gaps":[]}',
            MessageType.Thinking,
        )
        output(final_json, MessageType.Text)

    close_calls: list[Any] = []
    _install_fake_kimix(monkeypatch, fake_prompt_async, close_calls)
    monkeypatch.setattr(swarm, "_resolve_subagent_session", fake_resolve)
    monkeypatch.setattr(swarm, "_mark_session_read_only", lambda session: None)

    result = asyncio.run(
        run_readonly_goal_verifier("Fix a.py", parent_session=object())
    )
    assert result.verdict == "NEEDS_FIX"
    assert result.summary == "final answer"
    assert result.raw_output == final_json
    assert "draft in reasoning" not in result.raw_output
    assert len(result.gaps) == 1
    assert result.gaps[0].issue == "missing check"
    assert result.gaps[0].citation_verified is None
