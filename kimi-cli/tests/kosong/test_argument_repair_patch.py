"""Regression tests for kosong field-info / dict-repair patches and fallback notice (§15.5C.4)."""

from __future__ import annotations

import copy
from typing import Any, override

import pytest
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

import kosong.tooling as kt
from kimi_cli.tools.file.bash.bash_tool import BashParams
from kimi_cli.tools.file.edit.params import EditParams
from kosong.tooling import CallableTool2, ToolError, ToolOk, ToolReturnValue


def test_snake_to_camel_helper() -> None:
    assert kt._snake_to_camel("old_string") == "oldString"
    assert kt._snake_to_camel("file_path") == "filePath"
    assert kt._snake_to_camel("replace_all") == "replaceAll"
    assert kt._snake_to_camel("plain") == "plain"


def test_cached_model_field_info_includes_alias_choices_and_camel_case() -> None:
    known, _meta, _forbid, _valid = kt._cached_model_field_info(BashParams)
    assert known["workdir"] == "cwd"
    assert known["cwd"] == "cwd"
    assert known["working_directory"] == "cwd"
    assert known["command"] == "cmd"

    item_known, *_ = kt._cached_model_field_info(EditParams)
    assert item_known["edits"] == "edit"
    assert item_known["path"] == "file_path"
    assert item_known["filePath"] == "file_path"

    from kimi_cli.tools.file.edit.params import ReplaceEditItem

    ri_known, *_ = kt._cached_model_field_info(ReplaceEditItem)
    assert ri_known["oldString"] == "old"
    assert ri_known["newString"] == "new"
    assert ri_known["replaceAll"] == "replace_all"

    class Custom(BaseModel):
        model_config = ConfigDict(populate_by_name=True)
        internal_name: str = Field(
            default="", alias="wireAlias", validation_alias=AliasChoices("vcOne", "vc_two")
        )

    ck, *_ = kt._cached_model_field_info(Custom)
    assert ck["internal_name"] == "internal_name"
    assert ck["wireAlias"] == "internal_name"
    assert ck["vcOne"] == "internal_name"
    assert ck["vc_two"] == "internal_name"
    assert ck["vcTwo"] == "internal_name"
    assert ck["internalName"] == "internal_name"


def _validate_via_kosong_repair(model: type[BaseModel], data: dict[str, Any]) -> tuple[BaseModel, bool]:
    try:
        return model.model_validate(data), False
    except Exception:
        repaired = kt._repair_dict_for_model(data, model)
        return model.model_validate(repaired), True


def test_repair_dict_six_reference_cases_and_non_mutation() -> None:
    cases: list[tuple[type[BaseModel], dict[str, Any], bool]] = [
        (BashParams, {"script": "echo 1"}, True),
        (BashParams, {"workdir": "/tmp", "shell_command": "ls"}, True),
        (
            EditParams,
            {"file_path": "a.py", "edits": [{"oldString": "x", "newString": "y"}]},
            True,
        ),
        (
            EditParams,
            {"file_path": "a.py", "edits": [{"old_str": "x", "new_str": "y"}]},
            True,
        ),
        (
            EditParams,
            {
                "file_path": "a.py",
                "edits": [
                    {"oldString": "x", "newString": "y"},
                    {"oldString": "p", "newString": "q"},
                ],
            },
            True,
        ),
        (
            EditParams,
            {"file_path": "a.py", "edits": [{"old_string": "x", "new_string": "y"}]},
            False,
        ),
    ]
    originals = copy.deepcopy([c[1] for c in cases])

    results = []
    for idx, (model, data, expect_repair) in enumerate(cases):
        parsed, via_repair = _validate_via_kosong_repair(model, data)
        assert via_repair is expect_repair, f"case {idx}: via_repair={via_repair}"
        results.append(parsed)

    assert results[0].cmd == "echo 1"  # type: ignore[attr-defined]
    assert results[1].cmd == "ls" and results[1].cwd == "/tmp"  # type: ignore[attr-defined]
    assert results[2].edit[0].old == "x" and results[2].edit[0].new == "y"  # type: ignore[index,union-attr]
    # Stale `val` regression: repaired inner keys must survive list->scalar pass.
    assert results[3].edit[0].old == "x" and results[3].edit[0].new == "y"  # type: ignore[index,union-attr]
    assert [(e.old, e.new) for e in results[4].edit] == [("x", "y"), ("p", "q")]  # type: ignore[union-attr]
    assert results[5].edit[0].old == "x"  # type: ignore[index,union-attr]

    # Direct _repair_dict_for_model non-mutation check.
    for (_model, data, _exp), snap in zip(cases, originals):
        _ = kt._repair_dict_for_model(data, _model)
        assert data == snap


def test_repair_dict_custom_common_aliases_with_field_and_wire_target() -> None:
    class Model(BaseModel):
        model_config = ConfigDict(populate_by_name=True)
        x: str

    assert kt._repair_dict_for_model({"foo": "hi"}, Model, {"foo": "x"}) == {"x": "hi"}

    class AliasedModel(BaseModel):
        model_config = ConfigDict(populate_by_name=True)
        x: str = Field(alias="wire_name")

    repaired = kt._repair_dict_for_model({"foo": "hi"}, AliasedModel, {"foo": "wire_name"})
    assert AliasedModel.model_validate(repaired).x == "hi"


def test_repair_dict_preserves_guarded_wrap_validator_item_extras() -> None:
    from kimi_cli.tools.todo import Params as TodoParams

    # Nested item-level wrap validator intentionally rejects `notes`: outer repair
    # must not strip item fields that Todo's own wrap validator guards.
    inner = {"title": "Task", "status": "done", "notes": "keep me"}
    outer = {"todos": [inner]}
    repaired_outer = kt._repair_dict_for_model(outer, TodoParams)
    serialized = repr(repaired_outer)
    assert "notes" in serialized
    with pytest.raises(Exception, match="unexpected field 'notes'"):
        TodoParams.model_validate(repaired_outer)
    assert inner == {"title": "Task", "status": "done", "notes": "keep me"}

    # Top-level extra='forbid' stripping on the outer model still works.
    top_extra = {"todos": [{"title": "Task"}], "priority": 1}
    repaired_top = kt._repair_dict_for_model(top_extra, TodoParams)
    assert "priority" not in repaired_top
    TodoParams.model_validate(repaired_top)


def test_repair_dict_does_not_mutate_nested_caller_objects() -> None:
    data = {"workdir": "/tmp", "shell_command": "ls", "unmapped": {"keep": [1, 2]}}
    snap = copy.deepcopy(data)
    _ = kt._repair_dict_for_model(data, BashParams)
    assert data == snap


class _ClampParams(BaseModel):
    limit: int = Field(default=5, ge=1, le=10)
    command: str = ""


class _ClampTool(CallableTool2[_ClampParams]):
    name: str = "clamp_tool"
    description: str = "Clamp tool."
    params: type[_ClampParams] = _ClampParams

    async def __call__(self, params: _ClampParams) -> ToolReturnValue:
        return ToolOk(output=f"limit={params.limit} cmd={params.command}")


class _BashParamsSpyTool(CallableTool2[BashParams]):
    name: str = "bash_params_spy"
    description: str = "BashParams spy."
    params: type[BashParams] = BashParams

    async def __call__(self, params: BashParams) -> ToolReturnValue:
        return ToolOk(output=params.cmd)


class _FallbackErrorTool(CallableTool2[_ClampParams]):
    name: str = "fallback_err"
    description: str = "Returns an error after fallback repair."
    params: type[_ClampParams] = _ClampParams

    async def __call__(self, params: _ClampParams) -> ToolReturnValue:
        return ToolError(message="domain failure", brief="failed", output="partial")


@pytest.mark.asyncio
async def test_callable_tool2_fallback_notice_when_enabled() -> None:
    tool = _ClampTool()
    ret = await tool.call({"limit": 999, "command": "ls"}, report_repairs=True)
    assert ret.is_error is False
    assert isinstance(ret.output, str)
    assert "<tool-repair>" in ret.output
    assert "limit" in ret.output
    assert "limit=10" in ret.output

    # Key rename fallback via alias lookup also reports adjusted keys and never mutates input.
    btool = _BashParamsSpyTool()
    args = {"script": "echo hi"}
    snap = copy.deepcopy(args)
    bret = await btool.call(args, report_repairs=True)
    assert bret.is_error is False and isinstance(bret.output, str)
    assert bret.output.startswith("echo hi")
    assert "<tool-repair>" in bret.output
    assert "`cmd`" in bret.output
    assert "`script`" in bret.output
    assert args == snap

    # Error results keep is_error=True and message intact while surfacing the note.
    etool = _FallbackErrorTool()
    eret = await etool.call({"limit": 999}, report_repairs=True)
    assert eret.is_error is True
    assert eret.message == "domain failure"
    assert "<tool-repair>" in str(eret.output)


@pytest.mark.asyncio
async def test_callable_tool2_no_fallback_notice_on_clean_validation_or_legacy_default() -> None:
    tool = _ClampTool()
    clean = await tool.call({"limit": 5, "command": "ok"}, report_repairs=True)
    assert clean.output == "limit=5 cmd=ok"
    assert "<tool-repair>" not in clean.output

    # Direct tool.call without report_repairs preserves legacy exact output contract.
    default_ret = await tool.call({"limit": 999, "command": "ls"})
    assert default_ret.output == "limit=10 cmd=ls"
