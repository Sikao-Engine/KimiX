"""Tests for shared tool utilities."""

from pydantic import AliasChoices, BaseModel, Field

from kimi_cli.tools.utils import repair_json_string, repair_tool_arguments


class _SampleParams(BaseModel):
    items: list[dict[str, str]] | None = None
    query: str | None = None
    count: int | None = None


class _UnionStrParams(BaseModel):
    # Mirrors the subagent ``prompt`` field: a bare string is valid input and
    # must survive untouched even when it starts with '[' or '{'.
    prompt: str | list[str] = ""
    payload: list[str] | None = None


class TestRepairJsonString:
    def test_valid_array(self):
        assert repair_json_string('[{"a": "b"}]') == [{"a": "b"}]

    def test_valid_object(self):
        assert repair_json_string('{"a": "b"}') == {"a": "b"}

    def test_repairable_missing_bracket(self):
        assert repair_json_string('[{"a": "b"') == [{"a": "b"}]

    def test_not_json_returns_none(self):
        assert repair_json_string("hello world") is None

    def test_repairable_missing_colon(self):
        assert repair_json_string('{"a" "b"}') == {"a": "b"}

    def test_empty_string_returns_none(self):
        assert repair_json_string("") is None
        assert repair_json_string("   ") is None


class TestRepairToolArguments:
    def test_repairs_complex_field(self):
        args = {"items": '[{"title": "T"}]', "query": "hello"}
        result = repair_tool_arguments(_SampleParams, args)
        assert result["items"] == [{"title": "T"}]
        assert result["query"] == "hello"

    def test_leaves_string_field_alone(self):
        args = {"query": '{"not": "json"}'}
        result = repair_tool_arguments(_SampleParams, args)
        assert result["query"] == '{"not": "json"}'

    def test_unknown_field_left_alone(self):
        args = {"unknown": '["x"]'}
        result = repair_tool_arguments(_SampleParams, args)
        assert result["unknown"] == '["x"]'

    def test_non_string_values_unchanged(self):
        args = {"count": 42, "items": [{"a": "b"}]}
        result = repair_tool_arguments(_SampleParams, args)
        assert result["count"] == 42
        assert result["items"] == [{"a": "b"}]

    def test_none_returns_empty_dict(self):
        assert repair_tool_arguments(_SampleParams, None) == {}

    def test_list_returns_empty_dict(self):
        assert repair_tool_arguments(_SampleParams, []) == {}

    def test_tuple_like_returns_empty_dict(self):
        """A malformed positional/tuple-like input must not raise a dict() error."""
        assert repair_tool_arguments(_SampleParams, [("a", "b", "c")]) == {}

    def test_json_string_object_parsed(self):
        result = repair_tool_arguments(_SampleParams, '{"query": "hello"}')
        assert result == {"query": "hello"}

    def test_json_string_non_object_returns_empty(self):
        result = repair_tool_arguments(_SampleParams, '"hello"')
        assert result == {}


class TestRepairStrUnionField:
    def test_str_member_union_not_json_parsed(self):
        """A string valid for a ``str | list[str]`` field must never be repaired.

        The old rule only skipped plain ``str``/``Optional[str]`` fields, so a
        widened union (subagent ``prompt``) got JSON-parsed: a legitimate prompt
        beginning with ``[`` or ``{`` was silently turned into a list/dict.
        """
        for text in (
            "[read the file] and summarize",
            "{a: 1} fix this",
            "[1, 2, 3]",
        ):
            result = repair_tool_arguments(_UnionStrParams, {"prompt": text})
            assert result["prompt"] == text

    def test_non_string_field_still_repaired(self):
        args = {"payload": '["a", "b"]', "prompt": "do it"}
        result = repair_tool_arguments(_UnionStrParams, args)
        assert result["payload"] == ["a", "b"]
        assert result["prompt"] == "do it"


def test_repairs_alias_key_json_string() -> None:
    """`edits` (alias of EditParams.edit) JSON string is parsed and validates cleanly."""
    from kimi_cli.tools.file.edit.params import EditParams

    args = {
        "file_path": "a.py",
        "edits": '[{"old_string": "a", "new_string": "b"}]',
    }
    repaired = repair_tool_arguments(EditParams, args)
    assert isinstance(repaired["edits"], list)
    assert isinstance(args["edits"], str)  # caller dict never mutated
    validated = EditParams.model_validate(repaired)
    assert validated.edit is not None
    assert validated.edit[0].old == "a"
    assert validated.edit[0].new == "b"

    # Also exercise validation_alias / AliasChoices member lookup on non-str fields.
    class _ChoiceParams(BaseModel):
        payload: list[int] = Field(
            default_factory=list, validation_alias=AliasChoices("payload", "entries")
        )

    r_choice = repair_tool_arguments(_ChoiceParams, {"entries": "[1, 2, 3]"})
    assert r_choice["entries"] == [1, 2, 3]
    assert _ChoiceParams.model_validate(r_choice).payload == [1, 2, 3]


def test_alias_str_field_not_json_parsed() -> None:
    """`command` alias targets a `str` field: JSON-looking text stays a string."""
    from kimi_cli.tools.file.bash.bash_tool import BashParams
    from kimi_cli.tools.file.bash.pwsh_tool import PowershellParams

    raw = '["not", "json"]'
    r_bash = repair_tool_arguments(BashParams, {"command": raw})
    assert r_bash["command"] == raw and isinstance(r_bash["command"], str)
    assert BashParams.model_validate(r_bash).cmd == raw

    # AliasChoices member `cmd` on PowershellParams' `command: str` field.
    raw_obj = '{"not": "json"}'
    r_pwsh = repair_tool_arguments(PowershellParams, {"cmd": raw_obj})
    assert r_pwsh["cmd"] == raw_obj and isinstance(r_pwsh["cmd"], str)
    assert PowershellParams.model_validate(r_pwsh).command == raw_obj
