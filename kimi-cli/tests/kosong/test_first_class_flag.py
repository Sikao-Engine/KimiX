"""Tests for the `first_class` tool flag (second-class / deferred builtin tools).

``first_class`` is a loader hint, not part of the wire schema:

* every tool family defaults to first class (``True``);
* a subclass (or an instance) may declare ``first_class = False`` to become
  *second class* — withheld from the initial tool list and reachable only after
  ``tool_search`` revealed it;
* the flag must never be serialized: it is a ``ClassVar``, so it is absent from
  ``model_fields`` and from ``model_dump()`` (which feeds the wire/prompt).
"""

from __future__ import annotations

from typing import Any, override

from pydantic import BaseModel

from kosong.tooling import CallableTool, CallableTool2, ToolOk, ToolReturnValue


class _Params(BaseModel):
    text: str = ""


class _FirstClass(CallableTool2[_Params]):
    name: str = "first"
    description: str = "A first-class tool."
    params: type[_Params] = _Params

    @override
    async def __call__(self, params: _Params) -> ToolReturnValue:
        return ToolOk(output=params.text)


class _SecondClass(CallableTool2[_Params]):
    name: str = "second"
    description: str = "A second-class tool."
    brief_description = "Brief second-class summary."
    params: type[_Params] = _Params
    first_class = False

    @override
    async def __call__(self, params: _Params) -> ToolReturnValue:
        return ToolOk(output=params.text)


class _CallableToolBase(CallableTool):
    parameters: dict[str, Any] = {"type": "object", "properties": {}}

    @override
    async def __call__(self, arguments: dict[str, Any]) -> ToolReturnValue:
        return ToolOk(output="echo")


class _Echo(_CallableToolBase):
    name: str = "echo"
    description: str = "Echo."


def test_callable_tool2_defaults_to_first_class() -> None:
    tool = _FirstClass()
    assert _FirstClass.first_class is True
    assert tool.first_class is True
    assert tool.is_first_class is True


def test_callable_tool_subclass_defaults_to_first_class() -> None:
    tool = _Echo()
    assert _Echo.first_class is True
    assert tool.first_class is True


def test_first_class_is_a_class_var_not_a_schema_field() -> None:
    """A pydantic ``BaseModel`` must never turn the flag into a serialized field."""
    for tool in (_FirstClass(), _SecondClass(), _Echo()):
        schema = tool.base
        assert "first_class" not in type(schema).model_fields
        assert "first_class" not in schema.model_dump()
        assert "first_class" not in schema.model_dump_json()
        # The brief description is prompt metadata, never part of the tool schema.
        assert "brief_description" not in type(schema).model_fields
        assert "brief_description" not in schema.model_dump()
        assert "brief_description" not in schema.model_dump_json()


def test_tool_base_class_has_no_such_field() -> None:
    from kosong.tooling import Tool

    assert "first_class" not in Tool.model_fields
    assert "brief_description" not in Tool.model_fields


def test_second_class_requires_a_brief_description() -> None:
    """A second-class derive class must provide a non-empty brief description."""

    class _NoBrief(CallableTool2[_Params]):
        name: str = "no_brief"
        description: str = "A second-class tool without a brief."
        params: type[_Params] = _Params
        first_class = False

        @override
        async def __call__(self, params: _Params) -> ToolReturnValue:
            return ToolOk(output=params.text)

    try:
        _NoBrief()
    except ValueError as exc:
        assert "brief_description" in str(exc)
    else:  # pragma: no cover - the assertion above explains the failure
        raise AssertionError("second-class tool without brief_description must be rejected")

    assert _SecondClass().brief_description == "Brief second-class summary."


def test_subclass_override_is_readable_through_the_instance() -> None:
    tool = _SecondClass()
    assert _SecondClass.first_class is False
    assert tool.first_class is False
    assert tool.is_first_class is False
    # The flag never leaks into the serialized schema.
    assert "first_class" not in tool.base.model_dump()


def test_second_class_override_does_not_leak_to_other_families() -> None:
    assert CallableTool2.first_class is True
    assert _FirstClass.first_class is True
    assert _SecondClass.first_class is False
    assert _Echo.first_class is True


def test_instance_level_override_is_honored() -> None:
    """Documented escape hatch: a host may flip the flag per instance."""

    class _Toggle(_FirstClass):
        name: str = "toggle"
        brief_description = "Toggle brief."

        def __init__(self) -> None:
            super().__init__()
            self.first_class = False

    tool = _Toggle()
    assert tool.is_first_class is False
    # The class itself keeps the default: only this instance is second class.
    assert _Toggle.first_class is True


def test_is_first_class_falls_back_to_true_without_the_flag() -> None:
    """Any duck-typed tool without the attribute is treated as first class."""
    from types import SimpleNamespace

    from kimi_cli.soul.toolset import is_first_class_tool

    assert is_first_class_tool(SimpleNamespace(name="duck")) is True  # type: ignore[arg-type]
    assert is_first_class_tool(_Echo()) is True
    assert is_first_class_tool(_SecondClass()) is False
