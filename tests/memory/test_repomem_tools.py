"""Second-class agent tool metadata, Git gate, and CRUD tool round-trips."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import orjson
import pytest
from kosong.tooling import ToolOk

from kimix.memory.tools import (
    RepomemMutateParams,
    RepomemMutateTool,
    RepomemQueryParams,
    RepomemQueryTool,
)


def test_tool_metadata_second_class_and_brief() -> None:
    for cls, name in ((RepomemQueryTool, "repomem_query"), (RepomemMutateTool, "repomem_mutate")):
        assert cls.first_class is False
        assert isinstance(cls.brief_description, str) and len(cls.brief_description) > 10
        assert cls.name == name
        # Instantiate directly to verify CallableTool2 init works.
        inst = cls()
        assert inst.name == name


def test_manifest_registration_and_resolve_tool_class() -> None:
    root = Path(__file__).resolve().parents[2]
    d = json.loads((root / "src" / "kimix" / "agent_worker.json").read_text(encoding="utf-8"))
    assert "kimix.memory.tools:repomem_query" in d["agent"]["tools"]
    assert "kimix.memory.tools:repomem_mutate" in d["agent"]["tools"]
    assert "repomem_query" in d["agent"]["second_class_tools"]
    assert "repomem_mutate" in d["agent"]["second_class_tools"]

    from kimi_cli.tools import resolve_tool_class

    mod = importlib.import_module("kimix.memory.tools")
    assert resolve_tool_class(mod, "repomem_query") is RepomemQueryTool
    assert resolve_tool_class(mod, "repomem_mutate") is RepomemMutateTool


@pytest.mark.asyncio
async def test_tools_git_only_rejection(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    sess = SimpleNamespace(work_dir=plain)
    tq = RepomemQueryTool(session=sess)
    tm = RepomemMutateTool(session=sess)
    r1 = await tq(RepomemQueryParams(action="search", query="x"))
    r2 = await tm(RepomemMutateParams(action="add", title="t", body={"when": "w", "rule": "r"}))
    for r in (r1, r2):
        assert getattr(r, "is_error", False) is True
        assert "Git" in r.message
    assert list(plain.iterdir()) == []


@pytest.mark.asyncio
async def test_tools_query_mutate_roundtrip_and_policies(git_repo_factory) -> None:
    repo = git_repo_factory()
    sess = SimpleNamespace(work_dir=repo)
    tq = RepomemQueryTool(session=sess)
    tm = RepomemMutateTool(session=sess)

    add_res = await tm(
        RepomemMutateParams(
            action="add", kind="lesson", title="tool zebra rule", body={"when": "w", "rule": "r"},
            lifecycle="active", anchors=[{"path": "mod.py", "start_line": 1, "end_line": 3}],
        )
    )
    assert isinstance(add_res, ToolOk)
    mid = orjson.loads(add_res.output)["memory"]["id"]

    sr = await tq(RepomemQueryParams(action="search", query="zebra"))
    assert sr["id"] if False else isinstance(sr, ToolOk)
    ids = [c["id"] for c in orjson.loads(sr.output)["cards"]]
    assert mid in ids

    gr = await tq(RepomemQueryParams(action="get", memory_id=mid))
    assert orjson.loads(gr.output)["id"] == mid

    rl = await tq(RepomemQueryParams(action="reverse_lookup", path="mod.py", start_line=2, end_line=2))
    assert orjson.loads(rl.output)["direct"]

    # Patch without base_version rejected cleanly.
    pr_bad = await tm(RepomemMutateParams(action="patch", memory_id=mid, changes={"title": "x"}))
    assert getattr(pr_bad, "is_error", False) is True

    # Hard delete blocked by default agent policy.
    del_res = await tm(RepomemMutateParams(action="delete", memory_id=mid))
    assert getattr(del_res, "is_error", False) is True
    assert "archive" in del_res.message

    # Archive via tool works.
    arch = await tm(RepomemMutateParams(action="archive", memory_id=mid, base_version=1))
    assert isinstance(arch, ToolOk)


@pytest.mark.asyncio
async def test_mutate_rebind_targets_selected_anchor(git_repo_factory) -> None:
    tool = RepomemMutateTool(session=SimpleNamespace(work_dir=git_repo_factory()))
    added = await tool(RepomemMutateParams(
        action="add", kind="fact", title="example", body={"statement": "example"},
        anchors=[{"id": "a", "path": "mod.py", "start_line": 1, "end_line": 3},
                 {"id": "b", "path": "mod.py", "start_line": 5, "end_line": 7}],
    ))
    mid = orjson.loads(added.output)["memory"]["id"]
    rebound = await tool(RepomemMutateParams(
        action="rebind", memory_id=mid, base_version=1, anchor={"id": "a"},
        updates={"start_line": 2, "end_line": 3},
    ))
    starts = {a["id"]: a["start_line"] for a in orjson.loads(rebound.output)["memory"]["anchors"]}
    assert starts == {"a": 2, "b": 5}


@pytest.mark.asyncio
async def test_mutate_patch_cannot_replace_entire_body(git_repo_factory) -> None:
    tool = RepomemMutateTool(session=SimpleNamespace(work_dir=git_repo_factory()))
    result = await tool(RepomemMutateParams(
        action="add", kind="fact", title="example",
        body={"statement": "example", "rationale": "keep this field"},
    ))
    mid = orjson.loads(result.output)["memory"]["id"]
    patch = await tool(RepomemMutateParams(
        action="patch", memory_id=mid, base_version=1,
        changes={"body": {"_replace": True, "statement": "changed"}},
    ))
    assert patch.is_error


def test_work_dir_from_kaos_path(tmp_path: Path) -> None:
    """Agent session.work_dir is a KaosPath; the tool must open the right repo."""
    from kaos.path import KaosPath

    from kimix.memory.tools import _work_dir_from

    expected = tmp_path.resolve()
    assert _work_dir_from(None, SimpleNamespace(work_dir=KaosPath(str(tmp_path)))) == expected
    assert _work_dir_from(None, SimpleNamespace(work_dir=tmp_path)) == expected
    assert _work_dir_from(None, SimpleNamespace(work_dir=str(tmp_path))) == expected
    runtime = SimpleNamespace(builtin_args=SimpleNamespace(KIMI_WORK_DIR=KaosPath(str(tmp_path))))
    assert _work_dir_from(runtime, None) == expected
    assert _work_dir_from(SimpleNamespace(session=SimpleNamespace(work_dir=KaosPath(str(tmp_path)))), None) == expected
