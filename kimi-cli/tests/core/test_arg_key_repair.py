"""Tests for deterministic Stage-A argument key normalization (§15.5C)."""

from __future__ import annotations

import copy
import itertools
from typing import Any

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from kimi_cli.soul.arg_key_repair import normalize_arg_keys_stage_a
from kimi_cli.soul.toolset import _unsupported_argument_keys
from kimi_cli.tools.background import TaskOutputParams
from kimi_cli.tools.file.bash.bash_tool import BashParams
from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams
from kimi_cli.tools.file.edit.params import EditParams
from kimi_cli.tools.file.grep_local import Params as GrepParams
from kimi_cli.tools.file.write import Params as WriteParams
from kimi_cli.tools.prompt_common import MAX_TIMEOUT_SECONDS
from kimi_cli.tools.todo import Params as TodoParams
from kosong.tooling import _parameters_schema


def _wire_props(model: type[BaseModel]) -> dict[str, Any]:
    return dict(_parameters_schema(model).get("properties", {}))


def _run_stage_a(
    model: type[BaseModel], args: Any, *, pass_wire_props: bool = True
) -> Any:
    return normalize_arg_keys_stage_a(
        model,
        args,
        wire_properties=_wire_props(model) if pass_wire_props else None,
        max_timeout_seconds=MAX_TIMEOUT_SECONDS,
    )


@pytest.mark.parametrize("model", [BashParams, PowershellParams])
def test_script_and_shell_synonyms_map_to_command(model: type[BaseModel]) -> None:
    for src in ("script", "shell_command", "bash_command", "powershell_command"):
        out = _run_stage_a(model, {src: "echo hi"})
        assert out.arguments.get("command") == "echo hi", out
        assert src not in out.arguments
        assert any(src in n for n in out.notes)
        assert _unsupported_argument_keys(model, out.arguments) == []
        model.model_validate(out.arguments)


def test_declared_python_name_and_aliases_silently_normalize_to_wire_keys() -> None:
    # BashParams Python field `cmd` has wire alias `command`: silent, zero notes.
    r_cmd = _run_stage_a(BashParams, {"cmd": "ls"})
    assert r_cmd.arguments == {"command": "ls"}
    assert r_cmd.notes == []

    r_command = _run_stage_a(BashParams, {"command": "ls"})
    assert r_command.arguments == {"command": "ls"}
    assert r_command.notes == []

    # Declared working-directory aliases normalize silently to preferred wire key.
    for key in ("workdir", "cwd", "working_directory"):
        out = _run_stage_a(BashParams, {"command": "ls", key: "/tmp"})
        assert out.arguments == {"command": "ls", "workdir": "/tmp"}
        assert out.notes == []
        validated = BashParams.model_validate(out.arguments)
        assert validated.cwd == "/tmp"

    for key in ("cwd", "working_directory"):
        out = _run_stage_a(PowershellParams, {"command": "ls", key: "/tmp"})
        assert out.arguments == {"command": "ls", "workdir": "/tmp"}
        assert out.notes == []
        assert PowershellParams.model_validate(out.arguments).workdir == "/tmp"


def test_work_dir_and_directory_synonyms_map_to_shell_workdir() -> None:
    for src in ("work_dir", "workdir_path", "directory"):
        out_b = _run_stage_a(BashParams, {"command": "ls", src: "/tmp"})
        assert out_b.arguments["workdir"] == "/tmp"
        assert src not in out_b.arguments
        assert _unsupported_argument_keys(BashParams, out_b.arguments) == []
        assert BashParams.model_validate(out_b.arguments).cwd == "/tmp"

        out_p = _run_stage_a(PowershellParams, {"command": "ls", src: "/tmp"})
        assert out_p.arguments["workdir"] == "/tmp"
        assert src not in out_p.arguments
        assert _unsupported_argument_keys(PowershellParams, out_p.arguments) == []
        assert PowershellParams.model_validate(out_p.arguments).workdir == "/tmp"


def test_edit_path_and_file_path_and_camel_case_synonyms() -> None:
    # `path` is a declared validation alias on EditParams -> silent normalization.
    r_declared = _run_stage_a(EditParams, {"path": "a.py", "old_string": "x", "new_string": "y"})
    assert r_declared.arguments == {"file_path": "a.py", "old_string": "x", "new_string": "y"}
    assert r_declared.notes == []
    p = EditParams.model_validate(r_declared.arguments)
    assert p.file_path == "a.py"
    assert p.edit is not None and (p.edit[0].old, p.edit[0].new) == ("x", "y")

    # Non-declared camelCase `filePath` and synonyms on generic models.
    class FileModel(BaseModel):
        model_config = ConfigDict(populate_by_name=True)
        file_path: str = ""
        command: str = ""

    r_fp = _run_stage_a(FileModel, {"filePath": "b.py", "cmd": "ls"})
    assert r_fp.arguments == {"file_path": "b.py", "command": "ls"}

    class PathOnlyModel(BaseModel):
        file_path: str = ""

    r_path = _run_stage_a(PathOnlyModel, {"path": "c.py"})
    assert r_path.arguments == {"file_path": "c.py"}

    # Coupling Matrix #12 tuple: path + oldString/newString single-edit shorthand.
    out_c12 = _run_stage_a(EditParams, {"path": "e.py", "oldString": "p", "newString": "q"})
    assert _unsupported_argument_keys(EditParams, out_c12.arguments) == []
    p_c12 = EditParams.model_validate(out_c12.arguments)
    assert p_c12.file_path == "e.py"
    assert p_c12.edit is not None and (p_c12.edit[0].old, p_c12.edit[0].new) == ("p", "q")
    assert p_c12.resolved_mode == "replace"

    out_top = _run_stage_a(EditParams, {"path": "a.py", "oldText": "a", "newText": "b"})
    assert out_top.arguments["file_path"] == "a.py"
    assert out_top.arguments["old_string"] == "a"
    assert out_top.arguments["new_string"] == "b"
    assert "oldText" not in out_top.arguments and "newText" not in out_top.arguments
    assert _unsupported_argument_keys(EditParams, out_top.arguments) == []
    p_top = EditParams.model_validate(out_top.arguments)
    assert p_top.file_path == "a.py"
    assert p_top.edit is not None
    assert (p_top.edit[0].old, p_top.edit[0].new) == ("a", "b")
    assert p_top.resolved_mode == "replace"


def test_edit_nested_edits_normalization_dedup_and_e2e_validation() -> None:
    args = {
        "path": "a.py",
        "edits": [
            {"oldString": "x", "newString": "y"},
            {"oldText": "p", "newText": "q"},
            {"old_str": "m", "new_str": "n"},
        ],
    }
    out = _run_stage_a(EditParams, args)
    assert out.arguments["file_path"] == "a.py"
    edits = out.arguments["edits"]
    assert isinstance(edits, list) and len(edits) == 3
    assert [(e["old_string"], e["new_string"]) for e in edits] == [
        ("x", "y"),
        ("p", "q"),
        ("m", "n"),
    ]
    # Identical nested rename notes are deduplicated to one line per message.
    assert len(out.notes) == len(set(out.notes))
    assert sum("oldString" in n for n in out.notes) == 1
    assert _unsupported_argument_keys(EditParams, out.arguments) == []
    p = EditParams.model_validate(out.arguments)
    assert p.edit is not None
    assert [(e.old, e.new) for e in p.edit] == [("x", "y"), ("p", "q"), ("m", "n")]

    # Also validate the `edit` Python-name spelling mapping to `edits` wire alias.
    single = _run_stage_a(EditParams, {"file_path": "a.py", "edit": {"oldText": "s", "newText": "t"}})
    assert "edits" in single.arguments and "edit" not in single.arguments
    p_single = EditParams.model_validate(single.arguments)
    assert p_single.edit is not None and (p_single.edit[0].old, p_single.edit[0].new) == ("s", "t")


def test_grep_declared_path_never_hijacked_to_file_path() -> None:
    out = _run_stage_a(GrepParams, {"pattern": "needle", "path": "src"})
    assert out.arguments["path"] == "src"
    assert out.arguments["pattern"] == "needle"
    assert "file_path" not in out.arguments
    assert out.notes == []


def test_write_declared_content_never_hijacked() -> None:
    out = _run_stage_a(WriteParams, {"file_path": "a.txt", "content": "hello"})
    assert out.arguments.get("content") == "hello"
    assert "title" not in out.arguments
    WriteParams.model_validate(out.arguments)


@pytest.mark.parametrize("model", [BashParams, PowershellParams])
@pytest.mark.parametrize(
    "raw_ms,expected",
    [
        (30000, 30),
        (2500, 3),  # math.ceil(2500/1000) == 3
        (1001, 2),
        (500, 1),  # clamped minimum 1
        (0, 1),
        (-250, 1),
        (5_000_000, MAX_TIMEOUT_SECONDS),  # capped maximum 1200
    ],
)
def test_timeout_ms_ceil_and_clamping(
    model: type[BaseModel], raw_ms: Any, expected: int
) -> None:
    out = _run_stage_a(model, {"command": "ls", "timeoutMs": raw_ms})
    assert "timeoutMs" not in out.arguments
    assert out.arguments["timeout"] == expected
    assert sum("timeoutMs" in n for n in out.notes) == 1
    validated = model.model_validate(out.arguments)
    assert validated.timeout == expected


def test_timeout_ms_non_numeric_passed_to_pydantic_not_silently_one() -> None:
    for model in (BashParams, PowershellParams):
        out = _run_stage_a(model, {"command": "ls", "timeoutMs": "abc"})
        assert "timeoutMs" not in out.arguments
        assert out.arguments["timeout"] == "abc"
        assert out.notes
        with pytest.raises(ValidationError):
            model.model_validate(out.arguments)


def test_timeout_ms_with_explicit_timeout_keeps_seconds_and_drops_ms() -> None:
    for model in (BashParams, PowershellParams):
        out = _run_stage_a(model, {"command": "ls", "timeout": 45, "timeoutMs": 90000})
        assert out.arguments["timeout"] == 45
        assert "timeoutMs" not in out.arguments
        assert any("timeoutMs" in n and "timeout" in n for n in out.notes)
        assert model.model_validate(out.arguments).timeout == 45


@pytest.mark.parametrize("model", [BashParams, PowershellParams])
@pytest.mark.parametrize(
    "raw_t,expected",
    [(120000, 120), (30000, 30), (2000, MAX_TIMEOUT_SECONDS)],
)
def test_oversized_timeout_unit_and_cap_transparency(
    model: type[BaseModel], raw_t: int, expected: int
) -> None:
    out = _run_stage_a(model, {"command": "ls", "timeout": raw_t})
    assert out.arguments["timeout"] == expected
    assert out.notes
    assert model.model_validate(out.arguments).timeout == expected


@pytest.mark.parametrize("raw_t", [0, -5, 30, True])
def test_timeout_in_range_or_nonpositive_left_untouched(raw_t: Any) -> None:
    out = _run_stage_a(BashParams, {"command": "ls", "timeout": raw_t})
    assert out.arguments["timeout"] == raw_t
    assert out.notes == []
    if raw_t in (0, -5):
        with pytest.raises(ValidationError):
            BashParams.model_validate(out.arguments)


def test_custom_legacy_validator_models_leave_shadow_and_ms_keys_untouched() -> None:
    todo_args = {"title": "t", "status": "in_progress", "updates": [{"title": "u"}]}
    out_todo = _run_stage_a(TodoParams, todo_args)
    assert "title" in out_todo.arguments and out_todo.arguments["title"] == "t"
    assert out_todo.arguments["status"] == "in_progress"
    assert "updates" in out_todo.arguments

    out_task = _run_stage_a(TaskOutputParams, {"job_id": "j1", "timeout_ms": 1500})
    assert out_task.arguments.get("timeout_ms") == 1500
    assert "timeout" not in out_task.arguments
    validated = TaskOutputParams.model_validate(out_task.arguments)
    assert validated.timeout == 1  # 1500ms -> max(1, 1500//1000) = 1s via its own validator


def test_extra_allow_model_fully_exempt() -> None:
    class LooseParams(BaseModel):
        model_config = ConfigDict(extra="allow")
        command: str = ""

    args = {"script": "ls", "oldText": "x", "anything": 1}
    before = copy.deepcopy(args)
    out = _run_stage_a(LooseParams, args)
    assert out.arguments == before
    assert out.notes == []
    assert args == before


def test_conflicting_synonyms_resolved_deterministically_by_tier() -> None:
    # Preferred wire key `command` (tier 0) beats non-declared `script` (tier 2).
    out = _run_stage_a(BashParams, {"script": "other", "command": "canon"})
    assert out.arguments["command"] == "canon"
    assert any("dropped conflicting duplicate" in n for n in out.notes)

    # Identical duplicate values deduplicate silently (no conflict note).
    out_same = _run_stage_a(BashParams, {"script": "same", "command": "same"})
    assert out_same.arguments == {"command": "same"}
    assert out_same.notes == []  # identical duplicate silently deduplicated, no note


CASES_FOR_PROPERTIES: list[tuple[type[BaseModel], dict[str, Any]]] = [
    (BashParams, {"script": "ls", "work_dir": "/tmp"}),
    (BashParams, {"cmd": "ls", "cwd": "/tmp"}),
    (PowershellParams, {"script": "Get-Date", "timeoutMs": 2500}),
    (PowershellParams, {"command": "x", "timeout": 120000}),
    (PowershellParams, {"command": "x", "timeout": 2000}),
    (PowershellParams, {"command": "x", "timeoutMs": "bad"}),
    (EditParams, {"path": "a.py", "oldText": "a", "newText": "b"}),
    (EditParams, {"file_path": "a.py", "edits": [{"oldString": "a", "newString": "b"}]}),
    (BashParams, {"command": "keep", "script": "drop"}),
    (GrepParams, {"pattern": "x", "path": "src"}),
]


@pytest.mark.parametrize("model,args", CASES_FOR_PROPERTIES, ids=lambda v: getattr(v, "__name__", str(v))[:30])
def test_stage_a_non_mutation_idempotency_and_order_invariance(
    model: type[BaseModel], args: dict[str, Any]
) -> None:
    snapshot = copy.deepcopy(args)
    out = _run_stage_a(model, args)
    assert args == snapshot, "caller dict was mutated"

    out2 = _run_stage_a(model, out.arguments)
    assert out2.arguments == out.arguments
    assert out2.notes == []

    keys = list(args.keys())
    if len(keys) <= 4:
        perms = list(itertools.permutations(keys))
    else:  # pragma: no cover - defensive branch
        perms = [tuple(keys)]
    for perm in perms:
        shuffled = {k: args[k] for k in perm}
        out_p = _run_stage_a(model, shuffled)
        assert out_p.arguments == out.arguments
        assert sorted(out_p.notes) == sorted(out.notes)


def test_non_dict_and_non_model_defensive_inputs() -> None:
    assert normalize_arg_keys_stage_a(BashParams, None).arguments == {}  # type: ignore[arg-type]
    out = normalize_arg_keys_stage_a(object, {"a": 1})  # type: ignore[arg-type]
    assert out.arguments == {"a": 1} and out.notes == []
