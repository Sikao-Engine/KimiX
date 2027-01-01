"""Regression tests for the reported missing-title failure of the todo tool.

Reported symptom (real agent traffic)::

    1. `todos` — Value error, Invalid todo at index 0: Field required
      Received: [{"notes":"README lines 55-63 ...","status":"done"}, ...]
      Hint: this value is invalid — check field constraints.

Items shaped ``{notes, status}`` with no title must not fail with a bare
``Field required`` or be silently rewritten.  These tests pin the contract:

* ``notes``-only and ``description``-only items are rejected with an error that
  names the missing ``title``, lists accepted aliases, echoes the keys actually
  sent, and names unexpected fields (``notes``/``description`` are forbidden);
* removed fields (``notes``, ``criteria_id``, ``evidence``, ``supersedes_reason``)
  are rejected by ``Todo`` and ``Params`` alike;
* validation never mutates the caller's argument dict, even on failure;
* the emitted JSON schema keeps ``title`` required on a single, decoder-visible
  array path (no ``anyOf`` dilution), with a minimal ``children`` leaf shape and
  concise descriptions that do not invert salience.
"""

from __future__ import annotations

import copy
from typing import Any

import orjson
import pytest
from pydantic import ValidationError

from kimi_cli.soul.agent import Runtime
from kimi_cli.tools.todo import (
    _TODOLIST_DESCRIPTION,
    Params,
    Todo,
    TodoList,
)
from kosong.tooling import _parameters_schema

# The payload shape from the bug report: research citations in `notes`,
# `status` set, no title at all. It must now be rejected with a clear error.
NOTES_ONLY_ITEM: dict[str, Any] = {
    "notes": (
        "README lines 55-63 (Docs/Slides/多维表格边界), line 33 (私人/团队工作区改版), "
        "line 85 (权威与兼容边界); code_map.md line 26; section 7.1-7.3 内容创作, 14.3 symbol index."
    ),
    "status": "done",
}


def _item_schema() -> dict[str, Any]:
    """The ``todos`` array-item schema as the model sees it."""
    return _parameters_schema(Params)["properties"]["todos"]["items"]


class TestNotesOnlyItemIsRejected:
    """No silent title guessing: bad item shapes fail with actionable errors."""

    async def test_notes_only_item_error_names_title_aliases_and_notes(
        self, runtime: Runtime
    ) -> None:
        tool = TodoList(runtime)
        res = await tool.call({"todos": [dict(NOTES_ONLY_ITEM)]})
        assert res.is_error, "notes-only item must not silently create a todo"
        msg = res.message
        assert "'title'" in msg, msg
        assert "content" in msg and "task" in msg, msg
        assert "unexpected field 'notes'" in msg, msg
        assert "Keys received for this item: [notes, status]" in msg, msg
        assert tool._load_todos() == []

    async def test_several_notes_only_items_are_all_reported(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        items = [
            {"notes": "PRD.md §1/§4/§5/§7 + 2026-09-06 工作区增补", "status": "done"},
            {"notes": "ADR-0002/0004/0005/0006", "status": "done"},
            {"notes": "TEST_REPORT_CONTENT_WORKSPACE.md 主链/竞态", "status": "pending"},
        ]
        res = await tool.call({"todos": copy.deepcopy(items)})
        assert res.is_error, res.message
        msg = res.message
        assert "3 of 3 todo items are invalid" in msg, msg
        for idx in range(3):
            assert f"todos[{idx}]" in msg, msg
        assert tool._load_todos() == []

    async def test_description_only_item_is_rejected(self, runtime: Runtime) -> None:
        """`description` is not a title alias and is not rewritten to title/notes."""
        tool = TodoList(runtime)
        res = await tool.call(
            {"todos": [{"description": "Fix the SSE reconnect loop", "status": "pending"}]}
        )
        assert res.is_error, res.message
        msg = res.message
        assert "'title'" in msg, msg
        assert "unexpected field 'description'" in msg, msg
        assert "Keys received for this item: [description, status]" in msg, msg

    @pytest.mark.parametrize(
        "field", ["notes", "criteria_id", "evidence", "supersedes_reason"]
    )
    def test_removed_fields_are_forbidden(self, field: str) -> None:
        with pytest.raises(ValidationError) as exc_todo:
            Todo(title="A", **{field: "x"})
        assert any(
            err["loc"] == (field,) and err["type"] == "extra_forbidden"
            for err in exc_todo.value.errors()
        )

        with pytest.raises(ValidationError) as exc_params:
            Params(todos=[{"title": "X", field: "y"}])
        text = str(exc_params.value)
        assert f"unexpected field '{field}' (not in this item's shape)" in text
        assert "X" in text


class TestValidationErrorNamesTheField:
    """When recovery is impossible, say exactly what is missing and where."""

    async def test_missing_title_names_the_field(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        res = await tool.call({"todos": [{"status": "done"}]})
        assert res.is_error
        msg = res.message
        assert "'title'" in msg, msg
        assert "Field required" not in msg, msg
        # Accepted spellings + the keys actually sent, so the model can self-fix.
        assert "title" in msg and "task" in msg, msg
        assert "status" in msg, msg

    async def test_nested_child_reports_its_path(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        res = await tool.call(
            {
                "todos": [
                    {
                        "content": "root",
                        "status": "pending",
                        "children": [
                            {"content": "ok child", "status": "done"},
                            {"status": "done"},  # no title, nothing to derive
                        ],
                    }
                ]
            }
        )
        assert res.is_error
        msg = res.message
        assert "children[1]" in msg, msg
        assert "'title'" in msg, msg
        # The echoed keys must be the offending child's, not the valid root's.
        assert "Keys received for this item: [status]" in msg, msg
        # The root item is fine; blaming index 0 is the old, misleading message.
        assert "at index 0" not in msg, msg

    async def test_every_bad_index_reported_in_one_round_trip(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        res = await tool.call(
            {
                "todos": [
                    {"content": "fine", "status": "pending"},
                    {"status": "done"},
                    {"status": "pending"},
                    {"status": "in_progress"},
                ]
            }
        )
        assert res.is_error
        msg = res.message
        for idx in (1, 2, 3):
            assert f"[{idx}]" in msg, f"index {idx} not reported: {msg}"
        assert "3 of 4 todo items are invalid" in msg, msg

    async def test_single_problem_is_counted_per_item(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        res = await tool.call({"todos": [{"content": "fine", "status": "pending"}, {"status": "done"}]})
        assert res.is_error
        assert "1 of 2 todo items is invalid" in res.message, res.message

    async def test_unknown_title_key_is_reported_as_such(self, runtime: Runtime) -> None:
        """A typo'd title key must not vanish behind a bare 'Field required'."""
        tool = TodoList(runtime)
        res = await tool.call({"todos": [{"label": "ship it", "status": "pending"}]})
        assert res.is_error
        msg = res.message
        assert "'title'" in msg, msg
        assert "label" in msg, msg

    async def test_empty_title_names_the_field(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        res = await tool.call({"todos": [{"content": "   ", "status": "pending"}]})
        assert res.is_error
        assert "'title'" in res.message, res.message
        # Messages must stay readable: the pydantic text and the key echo are
        # separated by punctuation, not glued together.
        assert "only. Keys received" in res.message, res.message
    async def test_notes_only_update_is_rejected_while_bare_forms_still_work(
        self, runtime: Runtime
    ) -> None:
        """One item shape: notes-only updates are refused, titled/bare forms work."""
        tool = TodoList(runtime)
        res = await tool.call({"updates": [{"status": "done", "notes": "did the thing"}]})
        assert res.is_error, res.message
        assert "unexpected field 'notes'" in res.message
        assert "'title'" in res.message
        assert "did the thing" not in [t.title for t in tool._load_todos()]
        # A bare title list still works, and `content` is still accepted.
        assert not (await tool.call({"todos": ["third item"]})).is_error
        assert not (await tool.call({"todos": [{"content": "fourth", "status": "done"}]})).is_error


class TestArgumentsAreNeverMutated:
    """``_normalize_item_shape`` copies input dicts and never rewrites caller data."""

    async def test_extra_description_and_notes_survive_failed_call(
        self, runtime: Runtime
    ) -> None:
        tool = TodoList(runtime)
        args: dict[str, Any] = {
            "todos": [
                {
                    "title": "Wire up SSE reconnect",
                    "description": "detail",
                    "notes": "keep me",
                    "status": "done",
                }
            ]
        }
        snapshot = copy.deepcopy(args)
        res = await tool.call(args)
        assert args == snapshot, f"arguments were mutated in place: {args}"
        assert res.is_error, res.message
        assert "unexpected field 'description'" in res.message, res.message
        assert "unexpected field 'notes'" in res.message, res.message
        # The echoed `Last arguments:` JSON keeps the caller's original keys/values.
        assert '"description":"detail"' in res.message, res.message
        assert '"notes":"keep me"' in res.message, res.message

    def test_direct_model_validate_does_not_mutate_failed_item(self) -> None:
        sent = {"title": "Wire up SSE reconnect", "description": "d", "notes": "n"}
        snapshot = copy.deepcopy(sent)
        with pytest.raises(ValidationError):
            Todo.model_validate(sent)
        assert sent == snapshot

        sent_notes_only = {"notes": "did the thing", "status": "done"}
        snapshot_notes = copy.deepcopy(sent_notes_only)
        with pytest.raises(ValidationError):
            Todo.model_validate(sent_notes_only)
        assert sent_notes_only == snapshot_notes

    async def test_legacy_force_mode_survives_the_call(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        args: dict[str, Any] = {
            "todos": [{"content": "solo", "status": "done"}],
            "mode": "force_overwrite",
        }
        snapshot = copy.deepcopy(args)
        res = await tool.call(args)
        assert args == snapshot, f"arguments were mutated in place: {args}"
        assert not res.is_error, res.message


class TestTitleAliasesStillWork:
    """Leniency must not regress the accepted spellings."""

    async def test_alias_spellings_accepted(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        for key in ("content", "title", "task", "todo", "item", "name"):
            res = await tool.call({"todos": [{key: f"item via {key}", "status": "pending"}]})
            assert not res.is_error, f"{key}: {res.message}"
        titles = {t.title for t in tool._load_todos()}
        assert titles == {f"item via {k}" for k in ("content", "title", "task", "todo", "item", "name")}

    async def test_bare_string_items_accepted(self, runtime: Runtime) -> None:
        tool = TodoList(runtime)
        res = await tool.call({"todos": ["plain task"]})
        assert not res.is_error, res.message
        assert tool._load_todos()[0].title == "plain task"

    async def test_children_accept_bare_strings(self, runtime: Runtime) -> None:
        """``todos`` was lenient about bare strings; ``children`` was not."""
        tool = TodoList(runtime)
        res = await tool.call(
            {"todos": [{"content": "root", "status": "pending", "children": ["sub task", "other"]}]}
        )
        assert not res.is_error, res.message
        children = tool._load_todos()[0].children
        assert [c.title for c in children] == ["sub task", "other"]
        assert all(c.status == "pending" for c in children)

    async def test_single_todo_dict_still_accepted(self, runtime: Runtime) -> None:
        """Schema collapse to an array must not reject a single object."""
        tool = TodoList(runtime)
        res = await tool.call({"todos": {"content": "solo", "status": "pending"}})
        assert not res.is_error, res.message
        assert tool._load_todos()[0].title == "solo"

    async def test_update_single_dict_and_bare_string_still_accepted(self, runtime: Runtime) -> None:
        write = TodoList(runtime)
        assert not (await write.call({"todos": [{"content": "solo", "status": "pending"}]})).is_error
        tool = TodoList(runtime)
        res = await tool.call({"updates": {"title": "solo", "status": "done"}})
        assert not res.is_error, res.message
        res = await tool.call({"updates": ["solo"]})
        assert not res.is_error, res.message


class TestSchemaShape:
    """P2: required fields on a single decoder-visible path, P1: wording."""

    def test_one_item_shape_carries_writes_and_edits(self) -> None:
        """The batch synonyms now land on one field with one item shape."""
        todos = _parameters_schema(Params)["properties"]["todos"]
        assert "anyOf" not in todos
        assert todos["type"] == "array"
        item = todos["items"]
        assert "title" in item["required"]
        assert "`title`" in todos["description"]
        assert set(item["properties"]) == {
            "title",
            "status",
            "children",
            "parent",
            "rename_to",
            "complete",
            "fuzzy",
            "force",
        }
        assert item["additionalProperties"] is False
        assert item["description"] == "One todo item."
        # `status` is optional on the wire: omitted means keep / default pending.
        assert "status" not in item["required"]

    def test_todos_is_a_plain_array_without_anyof(self) -> None:
        todos = _parameters_schema(Params)["properties"]["todos"]
        assert "anyOf" not in todos, "single-item branch dilutes `required`"
        assert todos["type"] == "array"
        assert set(todos["items"]["required"]) == {"title"}

    def test_item_schema_emitted_once_per_nesting_level(self) -> None:
        schema = _parameters_schema(Params)
        # Full item title description appears once; children use the slim leaf copy.
        assert str(schema).count("Short imperative title") == 1
        assert str(schema).count("Sub-todo title.") == 1

    def test_todo_and_children_leaf_schema_are_concise(self) -> None:
        schema = Params.model_json_schema()
        todos = schema["properties"]["todos"]
        assert "anyOf" not in todos
        assert todos["items"] == {"$ref": "#/$defs/Todo"}

        todo_def = schema["$defs"]["Todo"]
        assert todo_def["additionalProperties"] is False
        assert todo_def["required"] == ["title"]
        assert "notes" not in todo_def["properties"]
        assert "description" not in todo_def["properties"]

        leaf = todo_def["properties"]["children"]["items"]
        assert set(leaf["properties"]) == {"title", "status"}
        assert leaf["required"] == ["title"]
        assert leaf["additionalProperties"] is False
        assert leaf["properties"]["title"]["description"] == "Sub-todo title."

    def test_title_description_is_actionable(self) -> None:
        desc = _item_schema()["properties"]["title"]["description"]
        assert "required" in desc.lower(), desc
        assert desc == "Short imperative title (required; item ID).", desc

    def test_tool_description_names_the_title_key(self) -> None:
        assert "`title`" in _TODOLIST_DESCRIPTION, _TODOLIST_DESCRIPTION
        # The "edits = status + notes" wording was the cue that produced the bug.
        assert "edits (status, notes" not in _TODOLIST_DESCRIPTION
        # One tool: the description must not send the model to a sibling.
        from kimi_cli.tools import RETIRED_TODO_TOOL_NAMES
        for retired in RETIRED_TODO_TOOL_NAMES:
            assert retired not in _TODOLIST_DESCRIPTION

    def test_status_wording_matches_the_schema(self) -> None:
        desc = _item_schema()["properties"]["status"]["description"]
        assert desc == "pending | in_progress | done.", desc
        for status in ("pending", "in_progress", "done"):
            assert status in desc, desc
        assert "completed" not in desc, desc

    def test_single_tool_fits_the_token_budget(self) -> None:
        """One tool must cost clearly less than the two it replaced.

        Measured before the merge: the two retired tools cost 4,452 + 5,111 = 9,563
        characters of schema + description per request.
        """
        schema = orjson.dumps(_parameters_schema(Params)).decode("utf-8")
        total = len(schema) + len(_TODOLIST_DESCRIPTION)
        assert total < 7_000, total
        assert total < 9_563 * 0.75, total
