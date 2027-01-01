"""Phase 4 Part A tests: apply_patch transaction, safeguards, formatter."""

from __future__ import annotations

import asyncio
import copy
import importlib
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest
from kaos.path import KaosPath

from kimi_cli.repo.metrics import read_retrieval_metrics
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.soul.toolset import KimiToolset
from kimi_cli.tools import resolve_tool_class
from kimi_cli.tools.file import apply_patch as apply_patch_mod
from kimi_cli.tools.file import session_bridge
from kimi_cli.tools.file.apply_patch import ApplyPatch, PatchError, parse_unified_patch
from kimi_cli.tools.file.apply_patch import Params as ApplyPatchParams
from kimi_cli.tools.file.edit import EditFile
from kimi_cli.tools.file.edit.params import EditParams
from kimi_cli.tools.file.edit_safety import EditParseGuard
from kimi_cli.tools.file.scope_guard import (
    check_whole_file_rewrite,
    get_edit_artifacts,
    read_edit_artifacts,
)
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.file.write import WriteFile
from kimi_cli.utils.content_hash import sha256_hex, xxh64_hex
from kimi_cli.utils.diff import format_unified_diff
from kimi_cli.wire.types import ToolCall
from tests.conftest import tool_call_context

REPO_ROOT = Path(__file__).resolve().parents[3]


def _patch_for(path: str, old: str, new: str) -> str:
    return format_unified_diff(old, new, path)


# ═══════════════════════════════════════════════════════════════════════════
# 1. apply_patch — multi-file atomic success / failure / rollback
# ═══════════════════════════════════════════════════════════════════════════


async def test_apply_patch_three_files_succeeds_atomically(
    runtime: Runtime, approval: Approval, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    f1, f2, f3 = root / "f1.py", root / "f2.py", root / "f3.py"
    f1.write_text("a = 1\nb = 2\n", encoding="utf-8")
    f2.write_text("x = 10\n", encoding="utf-8")
    f3.write_text("one\ntwo\nthree\n", encoding="utf-8")

    patch = (
        _patch_for("f1.py", "a = 1\nb = 2\n", "a = 1\nb = 20\n")
        + _patch_for("f2.py", "x = 10\n", "x = 100\n")
        + _patch_for("f3.py", "one\ntwo\nthree\n", "one\nTWO\nthree\n")
    )
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))

    assert not result.is_error, result.message
    assert "Applied patch to 3 file(s)" in result.message
    assert f1.read_text(encoding="utf-8") == "a = 1\nb = 20\n"
    assert f2.read_text(encoding="utf-8") == "x = 100\n"
    assert f3.read_text(encoding="utf-8") == "one\nTWO\nthree\n"


async def test_apply_patch_hunk_mismatch_leaves_all_files_untouched(
    runtime: Runtime, approval: Approval, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    f1, f2, f3 = root / "f1.py", root / "f2.py", root / "f3.py"
    originals = {
        f1: b"a = 1\nb = 2\n",
        f2: b"x = 10\n",
        f3: b"real content\nsecond line\n",
    }
    for path, data in originals.items():
        path.write_bytes(data)

    patch = (
        _patch_for("f1.py", "a = 1\nb = 2\n", "a = 1\nb = 20\n")
        + _patch_for("f2.py", "x = 10\n", "x = 100\n")
        # Hunk context does not exist in f3.py -> validation must fail.
        + _patch_for("f3.py", "not_present = 1\n", "not_present = 2\n")
    )
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))

    assert result.is_error
    assert result.brief == "Patch does not apply"
    assert "no files were modified" in result.message
    for path, data in originals.items():
        assert path.read_bytes() == data, f"{path.name} was modified on failed patch"


async def test_apply_patch_io_error_rolls_back_published_files(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(str(temp_work_dir))
    f1, f2, f3 = root / "f1.py", root / "f2.py", root / "f3.py"
    originals = {
        f1: b"a = 1\nb = 2\n",
        f2: b"x = 10\n",
        f3: b"one\ntwo\nthree\n",
    }
    for path, data in originals.items():
        path.write_bytes(data)

    real_write = apply_patch_mod.atomic_write_bytes_async
    published_paths: list[str] = []

    async def flaky_write(path: Path, data: bytes, **kwargs: Any) -> None:
        published_paths.append(str(path))
        if str(path).replace("\\", "/").endswith("f3.py"):
            raise OSError("simulated I/O failure")
        await real_write(path, data, **kwargs)

    monkeypatch.setattr(apply_patch_mod, "atomic_write_bytes_async", flaky_write)

    patch = (
        _patch_for("f1.py", "a = 1\nb = 2\n", "a = 1\nb = 20\n")
        + _patch_for("f2.py", "x = 10\n", "x = 100\n")
        + _patch_for("f3.py", "one\ntwo\nthree\n", "one\nTWO\nthree\n")
    )
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))

    assert result.is_error
    assert "Rolled back 2 previously published file(s)" in result.message
    assert len(published_paths) == 3
    for path, data in originals.items():
        assert path.read_bytes() == data, f"{path.name} not restored after rollback"


async def test_apply_patch_creates_and_deletes_files(
    runtime: Runtime, approval: Approval, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    obsolete = root / "obsolete.py"
    obsolete.write_text("old = 1\nold2 = 2\n", encoding="utf-8")
    patch = (
        "--- /dev/null\n"
        "+++ b/created.py\n"
        "@@ -0,0 +1,2 @@\n"
        "+first = 1\n"
        "+second = 2\n"
        "--- a/obsolete.py\n"
        "+++ /dev/null\n"
        "@@ -1,2 +0,0 @@\n"
        "-old = 1\n"
        "-old2 = 2\n"
    )
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))

    assert not result.is_error, result.message
    created = root / "created.py"
    assert created.read_text(encoding="utf-8") == "first = 1\nsecond = 2\n"
    assert not obsolete.exists()
    assert "created" in result.message and "deleted" in result.message


def test_parse_unified_patch_rejects_malformed_patches() -> None:
    with pytest.raises(PatchError):
        parse_unified_patch("")
    with pytest.raises(PatchError):
        parse_unified_patch("--- a/x.py\n+++ b/x.py\n")  # no hunks
    with pytest.raises(PatchError):
        parse_unified_patch("--- a/x.py\nnot a header\n@@ -1,1 +1,1 @@\n-a\n+b\n")


async def test_apply_patch_respects_protected_and_auto_generated_and_conflict_guards(
    runtime: Runtime, approval: Approval, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    tool = ApplyPatch(runtime, approval, session)

    # Protected path refusal.
    secret = root / "secret.txt"
    secret.write_text("token = 1\n", encoding="utf-8")
    session.custom_config["config_json"] = {"protected_write_paths": ["secret.txt"]}
    with tool_call_context("apply_patch"):
        protected = await tool(
            ApplyPatchParams(patch=_patch_for("secret.txt", "token = 1\n", "token = 2\n"))
        )
    assert protected.is_error
    assert protected.brief == "Protected path"
    assert secret.read_text(encoding="utf-8") == "token = 1\n"
    session.custom_config["config_json"] = {}

    # Auto-generated guard refusal.
    generated = root / "zz_generated.py"
    generated.write_text("value = 1\n", encoding="utf-8")
    with tool_call_context("apply_patch"):
        gen_refused = await tool(
            ApplyPatchParams(patch=_patch_for("zz_generated.py", "value = 1\n", "value = 2\n"))
        )
    assert gen_refused.is_error
    assert gen_refused.brief == "Auto-generated file"
    assert generated.read_text(encoding="utf-8") == "value = 1\n"

    # Conflict markers left by the patch are refused unless allow_conflicts.
    clean = root / "clean.py"
    clean.write_text("ok = 1\n", encoding="utf-8")
    marker_patch = _patch_for(
        "clean.py", "ok = 1\n", "<<<<<<< HEAD\nok = 1\n=======\nok = 2\n>>>>>>> other\n"
    )
    with tool_call_context("apply_patch"):
        refused = await tool(ApplyPatchParams(patch=marker_patch))
    assert refused.is_error
    assert refused.brief == "Conflict markers detected"
    assert clean.read_text(encoding="utf-8") == "ok = 1\n"
    with tool_call_context("apply_patch"):
        allowed = await tool(
            ApplyPatchParams(patch=marker_patch, allow_conflicts=True)
        )
    assert not allowed.is_error, allowed.message
    assert "<<<<<<< HEAD" in clean.read_text(encoding="utf-8")


# ═══════════════════════════════════════════════════════════════════════════
# 2. Expected-version stale rejection + patch_id idempotency
# ═══════════════════════════════════════════════════════════════════════════


async def test_write_stale_expected_hash_rejected_without_mutation(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
) -> None:
    target = Path(str(temp_work_dir)) / "stale_write.txt"
    target.write_text("value = 1\n", encoding="utf-8")

    stale = await write_file_tool(
        WriteParams(
            file_path=str(target),
            content="value = 2\n",
            expected_hash=xxh64_hex("value = 999\n"),
        )
    )
    assert stale.is_error
    assert stale.brief == "Stale version"
    assert target.read_text(encoding="utf-8") == "value = 1\n"

    stale_sha = await write_file_tool(
        WriteParams(
            file_path=str(target),
            content="value = 2\n",
            expected_sha256=sha256_hex("other content\n"),
        )
    )
    assert stale_sha.is_error
    assert stale_sha.brief == "Stale version"
    assert target.read_text(encoding="utf-8") == "value = 1\n"

    ok = await write_file_tool(
        WriteParams(
            file_path=str(target),
            content="value = 2\n",
            expected_hash=xxh64_hex("value = 1\n"),
        )
    )
    assert not ok.is_error, ok.message
    assert target.read_text(encoding="utf-8") == "value = 2\n"


async def test_edit_stale_expected_hash_rejected_without_mutation(
    edit_file_tool: EditFile, temp_work_dir: KaosPath
) -> None:
    target = Path(str(temp_work_dir)) / "stale_edit.txt"
    target.write_text("alpha\nbeta\n", encoding="utf-8")

    stale = await edit_file_tool(
        EditParams(
            path=str(target),
            old_string="alpha",
            new_string="ALPHA",
            expected_hash=xxh64_hex("stale content\n"),
        )
    )
    assert stale.is_error
    assert stale.brief == "Stale version"
    assert target.read_text(encoding="utf-8") == "alpha\nbeta\n"

    ok = await edit_file_tool(
        EditParams(
            path=str(target),
            old_string="alpha",
            new_string="ALPHA",
            expected_hash=xxh64_hex("alpha\nbeta\n"),
        )
    )
    assert not ok.is_error, ok.message
    assert target.read_text(encoding="utf-8") == "ALPHA\nbeta\n"


async def test_patch_id_idempotent_for_write_edit_and_apply_patch(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    write_file_tool: WriteFile,
    edit_file_tool: EditFile,
    temp_work_dir: KaosPath,
) -> None:
    root = Path(str(temp_work_dir))

    # write
    w_target = root / "idem_write.txt"
    first = await write_file_tool(
        WriteParams(file_path=str(w_target), content="one\n", patch_id="w-1")
    )
    assert not first.is_error, first.message
    replay = await write_file_tool(
        WriteParams(file_path=str(w_target), content="two\n", patch_id="w-1")
    )
    assert not replay.is_error
    assert replay.brief == "Already applied"
    assert w_target.read_text(encoding="utf-8") == "one\n"

    # edit + EditArtifact recording
    e_target = root / "idem_edit.txt"
    e_target.write_text("beta\n", encoding="utf-8")
    e_first = await edit_file_tool(
        EditParams(
            path=str(e_target),
            old_string="beta",
            new_string="gamma",
            patch_id="e-1",
        )
    )
    assert not e_first.is_error, e_first.message
    e_replay = await edit_file_tool(
        EditParams(
            path=str(e_target),
            old_string="gamma",
            new_string="delta",
            patch_id="e-1",
        )
    )
    assert not e_replay.is_error
    assert e_replay.brief == "Already applied"
    assert e_target.read_text(encoding="utf-8") == "gamma\n"

    artifacts = get_edit_artifacts(session)
    assert artifacts
    last = artifacts[-1]
    assert last.path.replace("\\", "/").endswith("idem_edit.txt")
    assert last.before_hash == xxh64_hex("beta\n")
    assert last.after_hash == xxh64_hex("gamma\n")
    assert "-beta" in last.unified_diff and "+gamma" in last.unified_diff
    persisted = read_edit_artifacts(session)
    assert any(
        str(record.get("patch_id")) == "e-1" for record in persisted
    )

    # apply_patch
    ap_target = root / "idem_patch.py"
    ap_target.write_text("n = 1\n", encoding="utf-8")
    patch = _patch_for("idem_patch.py", "n = 1\n", "n = 2\n")
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        ap_first = await tool(ApplyPatchParams(patch=patch, patch_id="ap-1"))
    assert not ap_first.is_error, ap_first.message
    assert ap_target.read_text(encoding="utf-8") == "n = 2\n"
    with tool_call_context("apply_patch"):
        ap_replay = await tool(
            ApplyPatchParams(
                patch=_patch_for("idem_patch.py", "n = 2\n", "n = 3\n"),
                patch_id="ap-1",
            )
        )
    assert not ap_replay.is_error
    assert ap_replay.brief == "Already applied"
    assert ap_target.read_text(encoding="utf-8") == "n = 2\n"


# ═══════════════════════════════════════════════════════════════════════════
# 3. Scope guard — whole-file rewrite warning + allowlist
# ═══════════════════════════════════════════════════════════════════════════


def test_check_whole_file_rewrite_detects_full_rewrite() -> None:
    old = "".join(f"old_{i} = {i}\n" for i in range(40))
    new = "".join(f"new_{i} = {i}\n" for i in range(40))
    warning, assessment = check_whole_file_rewrite(old, new, display_path="big.py")
    assert warning is not None
    assert "whole-file rewrite detected" in warning
    assert assessment.is_rewrite is True

    small_edit = old.replace("old_3 = 3\n", "old_3 = 333\n")
    assert check_whole_file_rewrite(old, small_edit, display_path="big.py")[0] is None
    # Files with <= 30 lines never trigger the warning.
    short_old = "a = 1\nb = 2\n"
    short_new = "c = 3\nd = 4\n"
    assert check_whole_file_rewrite(short_old, short_new)[0] is None


async def test_write_whole_file_rewrite_warns_and_records_waste_telemetry(
    write_file_tool: WriteFile, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    target = root / "rewrite_me.py"
    old = "".join(f"old_{i} = {i}\n" for i in range(40))
    new = "".join(f"new_{i} = {i}\n" for i in range(40))
    target.write_text(old, encoding="utf-8")

    result = await write_file_tool(WriteParams(path=str(target), content=new))
    assert not result.is_error, result.message
    assert "whole-file rewrite detected" in result.output
    records = read_retrieval_metrics(session)
    assert any(
        record.get("tool") == "edit_waste"
        and record.get("waste_kind") == "whole_file_rewrite"
        for record in records
    )

    # A small local overwrite of the same file must not warn.
    small = new.replace("new_3 = 3\n", "new_3 = 333\n")
    small_result = await write_file_tool(WriteParams(path=str(target), content=small))
    assert not small_result.is_error
    assert "whole-file rewrite" not in small_result.message


async def test_scope_allowlist_warns_on_out_of_scope_mutation(
    write_file_tool: WriteFile, session: Session, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    session.custom_config["config_json"] = {
        "scope": {"editable_allowlist": ["src/**"]}
    }

    outside = await write_file_tool(
        WriteParams(path=str(root / "outside.py"), content="x = 1\n")
    )
    assert not outside.is_error
    assert "editable_allowlist" in outside.output

    inside = await write_file_tool(
        WriteParams(path=str(root / "src" / "ok.py"), content="x = 1\n")
    )
    assert not inside.is_error
    assert "editable_allowlist" not in inside.message


# ═══════════════════════════════════════════════════════════════════════════
# 4. Config-gated post-edit formatter
# ═══════════════════════════════════════════════════════════════════════════


def _write_formatter_config(root: Path, script: Path) -> None:
    (root / ".kimix").mkdir(parents=True, exist_ok=True)
    command = shlex.join(
        [Path(sys.executable).as_posix(), script.as_posix(), "{file}"]
    )
    config = {
        "auto_format": True,
        "format_commands": {".py": command},
    }
    (root / ".kimix" / "config.json").write_text(
        orjson.dumps(config).decode("utf-8"), encoding="utf-8"
    )


async def test_formatter_disabled_by_default_and_runs_when_configured(
    write_file_tool: WriteFile,
    edit_file_tool: EditFile,
    temp_work_dir: KaosPath,
) -> None:
    root = Path(str(temp_work_dir))
    target = root / "fmt_target.py"
    target.write_text("x=1\n", encoding="utf-8")

    # Default (no config): formatter must not run.
    off = await write_file_tool(WriteParams(path=str(target), content="x=1\n"))
    assert not off.is_error, off.message
    assert target.read_text(encoding="utf-8") == "x=1\n"
    assert "post-edit formatter" not in off.output and "post-edit formatter" not in off.message

    script = root / "fmt_fixture.py"
    script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "p = Path(sys.argv[1])\n"
        "text = p.read_text(encoding='utf-8')\n"
        "p.write_text(text.replace('x=1', 'x = 1'), encoding='utf-8')\n",
        encoding="utf-8",
    )
    _write_formatter_config(root, script)

    # Configured via .kimix/config.json: write hook formats the edited file.
    on = await write_file_tool(WriteParams(path=str(target), content="x=1\n"))
    assert not on.is_error, on.message
    assert "post-edit formatter" in on.output
    assert target.read_text(encoding="utf-8") == "x = 1\n"

    # Edit hook also formats only the edited file.
    edit_target = root / "fmt_edit.py"
    edit_target.write_text("y=1\nx=1\n", encoding="utf-8")
    edited = await edit_file_tool(
        EditParams(path=str(edit_target), old_string="y=1", new_string="y=2")
    )
    assert not edited.is_error, edited.message
    assert "post-edit formatter" in edited.output
    assert edit_target.read_text(encoding="utf-8") == "y=2\nx = 1\n"


async def test_formatter_unparsable_output_is_reverted(
    write_file_tool: WriteFile, temp_work_dir: KaosPath
) -> None:
    root = Path(str(temp_work_dir))
    bad_script = root / "bad_fmt.py"
    bad_script.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).write_text('def broken(:\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )
    _write_formatter_config(root, bad_script)

    target = root / "fmt_revert.py"
    target.write_text("z = 1\n", encoding="utf-8")
    result = await write_file_tool(
        WriteParams(path=str(target), content="z = 1\n")
    )
    assert not result.is_error, result.message
    assert target.read_text(encoding="utf-8") == "z = 1\n"
    assert "post-edit formatter" not in result.output and "post-edit formatter" not in result.message


# ═══════════════════════════════════════════════════════════════════════════
# 5. apply_patch second-class gating + manifest registration
# ═══════════════════════════════════════════════════════════════════════════


def _tool_call(name: str, arguments: dict[str, Any], call_id: str = "tc-1") -> ToolCall:
    return ToolCall(
        id=call_id,
        function=ToolCall.FunctionBody(
            name=name, arguments=orjson.dumps(arguments).decode("utf-8")
        ),
    )


async def _handle(toolset: KimiToolset, tool_call: ToolCall) -> Any:
    result = toolset.handle(tool_call)
    if isinstance(result, asyncio.Task):
        return await result
    return result


async def test_apply_patch_is_second_class_gated_and_discoverable(
    runtime: Runtime,
    approval: Approval,
    session: Session,
    temp_work_dir: KaosPath,
) -> None:
    target = Path(str(temp_work_dir)) / "gated.py"
    target.write_text("v = 1\n", encoding="utf-8")
    patch = _patch_for("gated.py", "v = 1\n", "v = 2\n")

    tool = ApplyPatch(runtime, approval, session)
    toolset = KimiToolset()
    toolset.add(tool, source="builtin")

    assert ApplyPatch.first_class is False
    assert ApplyPatch.name == "apply_patch"
    assert "apply_patch" not in {t.name for t in toolset.tools}
    assert "apply_patch" not in {t.name for t in toolset.sorted_tools}
    assert "apply_patch" in {t.name for t in toolset.all_registered_tools()}
    assert toolset.is_second_class("apply_patch") is True
    assert toolset.is_deferred("apply_patch") is True
    search_tool = toolset.find("tool_search")
    assert search_tool is not None
    assert "`apply_patch`" in search_tool.base.description

    # Direct call before tool_search is rejected WITHOUT executing tool logic.
    rejected = await _handle(
        toolset, _tool_call("apply_patch", {"patch": patch})
    )
    assert rejected.return_value.is_error is True
    assert rejected.return_value.brief == "Call tool_search first"
    assert "tool_search" in rejected.return_value.message
    assert rejected.return_value.output == ""
    assert target.read_text(encoding="utf-8") == "v = 1\n"

    # Discoverable via tool_search; afterwards it executes.
    found = await _handle(
        toolset, _tool_call("tool_search", {"exact_name": "apply_patch"}, "tc-s")
    )
    assert found.return_value.is_error is False
    payload = orjson.loads(found.return_value.output)
    assert "apply_patch" in payload["activated"]
    assert payload["tools"][0]["name"] == "apply_patch"
    assert payload["tools"][0]["tier"] == "second_class"

    executed = await _handle(
        toolset, _tool_call("apply_patch", {"patch": patch}, "tc-2")
    )
    assert executed.return_value.is_error is False, executed.return_value.message
    assert target.read_text(encoding="utf-8") == "v = 2\n"


def test_apply_patch_registered_in_registries_and_manifests() -> None:
    module = importlib.import_module("kimi_cli.tools.file")
    resolved = resolve_tool_class(module, "apply_patch")
    assert resolved is not None and resolved.__name__ == "ApplyPatch"
    assert resolve_tool_class(module, "ApplyPatch") is resolved

    agent_yaml = (
        REPO_ROOT
        / "kimi-cli"
        / "src"
        / "kimi_cli"
        / "agents"
        / "default"
        / "agent.yaml"
    ).read_text(encoding="utf-8")
    assert "kimi_cli.tools.file:ApplyPatch" in agent_yaml
    # Deferred apply_patch (first_class=False) is registered in the default CLI
    # manifest and the kimix worker/subagent manifests so all coding agents can
    # discover it on demand via tool_search without bloating initial schemas.
    for name in ("agent_worker.json", "agent_subagent.json"):
        data = orjson.loads((REPO_ROOT / "src" / "kimix" / name).read_bytes())
        assert "kimi_cli.tools.file:apply_patch" in data["agent"]["tools"], name


# ═══════════════════════════════════════════════════════════════════════════
# 6. Early smoke checks — bridge diagnostics surfaced by EditParseGuard
# ═══════════════════════════════════════════════════════════════════════════


async def test_edit_parse_guard_surfaces_bridge_diagnostics_smoke_check(
    session: Session, temp_work_dir: KaosPath
) -> None:
    target = Path(str(temp_work_dir)) / "smoke_target.py"
    target.write_text("x = 1\n", encoding="utf-8")
    session_bridge.clear_last_diagnostics()
    try:
        session_bridge._record_last_diagnostics(
            [str(target)],
            None,
            [
                session_bridge.BridgeDiagnostic(
                    path=str(target),
                    line=2,
                    col=1,
                    severity="error",
                    code="E9",
                    message="mock diagnostic",
                )
            ],
        )
        guard = EditParseGuard(session, variant="replace", arg={})
        await guard.observe_applied(str(target), "x = 1\n", "x = 2\n")
        notes = await guard.finish()
        assert any(
            "Smoke check" in note and "mock diagnostic" in note for note in notes
        ), notes
    finally:
        session_bridge.clear_last_diagnostics()


async def test_apply_patch_blocked_in_read_only_mode(
    runtime: Runtime, temp_work_dir: KaosPath
) -> None:
    target = Path(str(temp_work_dir)) / "ro.py"
    target.write_text("v = 1\n", encoding="utf-8")
    patch = "--- a/ro.py\n+++ b/ro.py\n@@ -1 +1 @@\n-v = 1\n+v = 2\n"

    ro_runtime = copy.copy(runtime)
    ro_runtime.read_only = True
    toolset = KimiToolset(runtime=ro_runtime)
    toolset.add(
        ApplyPatch(ro_runtime, approval=runtime.approval, session=runtime.session),
        source="builtin",
    )

    # Activate second-class tool first, then verify read-only blocks execution.
    await _handle(toolset, _tool_call("tool_search", {"exact_name": "apply_patch"}, "ro-s"))
    blocked = await _handle(toolset, _tool_call("apply_patch", {"patch": patch}, "ro-1"))
    assert blocked.return_value.is_error is True
    assert "read-only" in blocked.return_value.message.lower()
    assert target.read_text(encoding="utf-8") == "v = 1\n"


async def test_apply_patch_outside_workspace_requests_edit_outside_action(
    runtime: Runtime, tmp_path: Path
) -> None:
    from kimi_cli.tools.file import FileActions

    outside = tmp_path / "outside_target.py"
    outside.write_text("a = 1\n", encoding="utf-8")
    outside_str = str(outside).replace("\\", "/")
    patch = (
        f"--- a/{outside_str}\n"
        f"+++ b/{outside_str}\n"
        "@@ -1 +1 @@\n"
        "-a = 1\n"
        "+a = 2\n"
    )
    recorded_actions: list[Any] = []

    class _RecordingApproval:
        async def request(self, sender: str, action: Any, description: str, display: Any = None):
            recorded_actions.append(action)
            return SimpleNamespace(__bool__=lambda self: True)

    tool = ApplyPatch(runtime, approval=_RecordingApproval(), session=runtime.session)  # type: ignore[arg-type]
    ret = await tool(ApplyPatchParams(patch=patch))
    assert not ret.is_error, ret.message
    assert recorded_actions == [FileActions.EDIT_OUTSIDE]
    assert outside.read_text(encoding="utf-8") == "a = 2\n"


async def test_apply_patch_revert_restores_write_tracking(
    runtime: Runtime, approval: Approval, session: Session, temp_work_dir: KaosPath
) -> None:
    """A reverted patch must leave the write-tracking on the restored content.

    `record_tool_file_write` is consulted by the stale-anchor snapshot recovery:
    if it still held the rejected (unparsable) text, a later correct edit based
    on the restored file would be refused as a stale anchor.
    """
    from kimi_cli.tools.concurrency import is_last_tool_file_write

    root = Path(str(temp_work_dir))
    target = root / "broken.py"
    original = "def f():\n    return 1\n"
    target.write_text(original, encoding="utf-8")

    patch = _patch_for(
        "broken.py",
        original,
        "def f(:\n    return 1\n",
    )
    tool = ApplyPatch(runtime, approval, session)
    with tool_call_context("apply_patch"):
        result = await tool(ApplyPatchParams(patch=patch))

    assert result.is_error
    assert result.brief == "Patch reverted (syntax error)"
    assert target.read_text(encoding="utf-8") == original
    assert is_last_tool_file_write(target, original)
