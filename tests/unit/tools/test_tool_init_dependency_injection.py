"""Pins the corner cases of ``KimiToolset._load_tool`` dependency injection.

Regression (session create aborted with
``ValueError: Tool dependency not found: Any``):

``RepomemQueryTool.__init__(self, runtime: Any = None, session: Any = None,
**kwargs: Any)`` was registered in ``src/kimix/agent_worker.json``. The loader
walked *every* parameter of the constructor, treated the ``**kwargs`` catch-all
as a positional dependency, found no dependency registered for its ``Any``
annotation and no default value, and raised — killing the whole CLI at startup.

The loader therefore:

* injects only ``POSITIONAL_ONLY`` / ``POSITIONAL_OR_KEYWORD`` parameters;
* resolves stringified annotations per parameter (a single unresolvable
  ``TYPE_CHECKING`` type must not disable injection for its siblings);
* treats ``Any`` / unresolvable annotations as non-injectable (fall back to the
  parameter default, raise only when the parameter is required).
"""

from __future__ import annotations

import typing
from types import SimpleNamespace
from typing import Annotated, Any, Optional

import pytest
from kosong.tooling import CallableTool2, ToolReturnValue
from pydantic import BaseModel

from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.toolset import KimiToolset

if typing.TYPE_CHECKING:  # resolved only by type checkers: get_type_hints() fails on it
    from kimi_cli._never_imported import SomeTypeCheckingOnlyType  # type: ignore[import-not-found]


class _Params(BaseModel):
    value: str = ""


class _KwargsTool(CallableTool2[_Params]):
    name: str = "test_kwargs_tool"
    description: str = "dummy"
    params: type[_Params] = _Params

    def __init__(self, runtime: Any = None, session: Any = None, **kwargs: Any) -> None:
        super().__init__()
        self._runtime = runtime
        self._session = session
        self._kwargs = kwargs

    async def __call__(self, params: _Params) -> ToolReturnValue:  # pragma: no cover
        raise NotImplementedError


class _BareAnyTool(CallableTool2[_Params]):
    name: str = "test_bare_any_tool"
    description: str = "dummy"
    params: type[_Params] = _Params

    def __init__(self, runtime: Any) -> None:
        super().__init__()
        self._runtime = runtime

    async def __call__(self, params: _Params) -> ToolReturnValue:  # pragma: no cover
        raise NotImplementedError


class _StringAndUnresolvableTool(CallableTool2[_Params]):
    """One unresolvable sibling must not break the injection of the other."""

    name: str = "test_string_annotation_tool"
    description: str = "dummy"
    params: type[_Params] = _Params

    def __init__(
        self,
        runtime: Runtime | None = None,
        other: SomeTypeCheckingOnlyType | None = None,  # noqa: F821
        session: Optional[Session] = None,
    ) -> None:
        super().__init__()
        self._runtime = runtime
        self._other = other
        self._session = session

    async def __call__(self, params: _Params) -> ToolReturnValue:  # pragma: no cover
        raise NotImplementedError


class _AnnotatedTool(CallableTool2[_Params]):
    name: str = "test_annotated_tool"
    description: str = "dummy"
    params: type[_Params] = _Params

    def __init__(self, runtime: Annotated[Runtime, "injected"] | None = None) -> None:
        super().__init__()
        self._runtime = runtime

    async def __call__(self, params: _Params) -> ToolReturnValue:  # pragma: no cover
        raise NotImplementedError


class _KeywordOnlyTool(CallableTool2[_Params]):
    """Keyword-only parameters are never injected (they keep their defaults)."""

    name: str = "test_keyword_only_tool"
    description: str = "dummy"
    params: type[_Params] = _Params

    def __init__(self, *, approval: Any | None = None) -> None:
        super().__init__()
        self._approval = approval

    async def __call__(self, params: _Params) -> ToolReturnValue:  # pragma: no cover
        raise NotImplementedError


@pytest.fixture
def deps() -> dict[type[Any], Any]:
    session = SimpleNamespace(work_dir=None)
    runtime = SimpleNamespace(session=session)
    return {Runtime: runtime, Session: session, SimpleNamespace: "stub"}


def _load(cls: type, deps: dict[type[Any], Any]) -> Any:
    return KimiToolset._load_tool(f"{cls.__module__}:{cls.__name__}", deps)


def test_kwargs_and_any_defaults_do_not_abort_loading(deps: dict[type[Any], Any]) -> None:
    tool = _load(_KwargsTool, deps)
    assert isinstance(tool, _KwargsTool)
    assert tool._runtime is None and tool._session is None and tool._kwargs == {}


def test_bare_any_dependency_reports_class_and_parameter(deps: dict[type[Any], Any]) -> None:
    with pytest.raises(ValueError) as excinfo:
        _load(_BareAnyTool, deps)
    message = str(excinfo.value)
    assert "Tool dependency not found" in message
    assert "runtime" in message


def test_stringified_and_optional_annotations_are_injected(deps: dict[type[Any], Any]) -> None:
    tool = _load(_StringAndUnresolvableTool, deps)
    assert tool._runtime is deps[Runtime]
    assert tool._session is deps[Session]
    assert tool._other is None


def test_annotated_dependency_is_injected(deps: dict[type[Any], Any]) -> None:
    tool = _load(_AnnotatedTool, deps)
    assert tool._runtime is deps[Runtime]


def test_keyword_only_parameters_are_not_injected(deps: dict[type[Any], Any]) -> None:
    tool = _load(_KeywordOnlyTool, deps)
    assert tool._approval is None


def test_dependency_registered_as_none_is_still_injected() -> None:
    """``{VFS: None}`` is a real registration — never treat it as missing."""

    class _FalsyDep:
        pass

    class _FalsyDepTool(CallableTool2[_Params]):
        name: str = "test_falsy_dep_tool"
        description: str = "dummy"
        params: type[_Params] = _Params

        def __init__(self, runtime: _FalsyDep | None = "NOT-INJECTED") -> None:  # type: ignore[assignment]
            super().__init__()
            self._runtime = runtime

        async def __call__(self, params: _Params) -> ToolReturnValue:  # pragma: no cover
            raise NotImplementedError

    globals().update(_FalsyDep=_FalsyDep, _FalsyDepTool=_FalsyDepTool)
    tool = KimiToolset._load_tool(f"{__name__}:_FalsyDepTool", {_FalsyDep: None})
    assert tool._runtime is None



def test_repomem_tools_load_with_injected_runtime_and_session() -> None:
    """The exact classes that broke session creation must load cleanly."""
    session = SimpleNamespace(work_dir=None)
    runtime = SimpleNamespace(session=session)
    deps: dict[type[Any], Any] = {Runtime: runtime, Session: session}
    for ref in ("kimix.memory.tools:repomem_query", "kimix.memory.tools:repomem_mutate"):
        tool = KimiToolset._load_tool(ref, deps)
        assert tool is not None
        assert tool._runtime is runtime
        assert tool._session is session
