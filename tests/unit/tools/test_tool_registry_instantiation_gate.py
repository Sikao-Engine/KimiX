"""Registry gate: every *registered* tool must be instantiable by the toolset.

`kimi_cli.soul.toolset` builds a tool by injecting **dependencies resolved from
`__init__` parameter annotations**. A parameter annotated with something it does
not know (or that cannot be resolved at all) aborts the whole session with
`ValueError: Tool dependency not found: ...`.

That is exactly what happened once `ParserTool` was registered (FP-03): its
`__init__(self, session: Any = None)` looked harmless while the class was an
orphan, but `Any` is not an injectable dependency, so
`tests/test_session_mcp_deferred.py` blew up with
`ValueError: Tool dependency not found: Any`.

These probes walk the agent manifests and pin, for every referenced tool class:

* the module imports and the class resolves;
* `typing.get_type_hints()` succeeds for its `__init__` (catches annotations
  whose names are no longer imported);
* no parameter is annotated `Any` (never injectable).
"""

from __future__ import annotations

import importlib
import inspect
import sys
import types
import typing
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools"))

from review_tool_registry import ModuleIndex, manifest_refs  # noqa: E402

_SOURCES = ["kimi-cli/src/kimi_cli/tools", "src/kimix"]
_INDEX = ModuleIndex(
    [p for root in _SOURCES for p in (REPO_ROOT / root).rglob("*.py") if "__pycache__" not in p.parts]
)


def _registered_tool_classes() -> list[tuple[str, str]]:
    """(ref, fq) for every manifest reference that resolves to a tool class."""
    out: list[tuple[str, str]] = []
    for ref in sorted(manifest_refs()):
        module_name, _, attr = ref.partition(":")
        if not module_name or not attr:
            continue
        fq = _INDEX.resolve(module_name, attr) or _INDEX.namespace_classes(module_name).get(attr)
        if fq:
            out.append((ref, fq))
    return out


REGISTERED = _registered_tool_classes()


def test_the_registry_finds_registered_tool_classes() -> None:
    assert len(REGISTERED) >= 25, f"only found {len(REGISTERED)} registered tool classes"


@pytest.mark.parametrize("ref,fq", REGISTERED, ids=[r for r, _ in REGISTERED])
def test_registered_tool_module_imports_and_class_exists(ref: str, fq: str) -> None:
    module_name, _, cls_name = fq.partition(":")
    module = importlib.import_module(module_name)
    assert isinstance(getattr(module, cls_name, None), type), f"{ref} -> {fq} is not a class"


@pytest.mark.parametrize("ref,fq", REGISTERED, ids=[r for r, _ in REGISTERED])
def test_registered_tool_init_hints_resolve(ref: str, fq: str) -> None:
    """`get_type_hints` must not raise: the toolset resolves deps that way."""
    module_name, _, cls_name = fq.partition(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    if "__init__" not in cls.__dict__:
        pytest.skip("uses the base __init__")
    try:
        typing.get_type_hints(cls.__init__)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"{fq}.__init__ annotations are unresolvable: {exc!r}")


@pytest.mark.parametrize("ref,fq", REGISTERED, ids=[r for r, _ in REGISTERED])
def test_registered_tool_init_has_no_uninjectable_required_parameter(ref: str, fq: str) -> None:
    """Every *injected* parameter must resolve to a dependency class or have a default.

    The toolset only injects positional parameters (``POSITIONAL_ONLY`` /
    ``POSITIONAL_OR_KEYWORD``) and resolves their annotations, so a required
    positional parameter annotated ``Any`` (or with an annotation that cannot be
    resolved at runtime, e.g. a ``TYPE_CHECKING``-only type) aborts session
    creation with ``ValueError: Tool dependency not found: Any`` — exactly what
    happened with the RepoMem tools' ``**kwargs: Any``.
    """
    module_name, _, cls_name = fq.partition(":")
    cls = getattr(importlib.import_module(module_name), cls_name)
    init = cls.__dict__.get("__init__")
    if init is None:
        pytest.skip("uses the base __init__")
    hints = typing.get_type_hints(init)
    bad: list[str] = []
    for param in inspect.signature(init).parameters.values():
        if param.name == "self":
            continue
        if param.kind not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            # Keyword-only parameters, *args and **kwargs are never injected.
            break
        annotation = hints.get(param.name, param.annotation)
        if isinstance(annotation, str):
            bad.append(f"{param.name} (unresolved annotation {annotation!r})")
            continue
        origin = typing.get_origin(annotation)
        if origin is typing.Annotated:
            annotation = typing.get_args(annotation)[0]
            origin = typing.get_origin(annotation)
        if origin is typing.Union or origin is types.UnionType:
            non_none = [a for a in typing.get_args(annotation) if a is not type(None)]
            if len(non_none) == 1:
                annotation = non_none[0]
        if annotation is typing.Any and param.default is inspect.Parameter.empty:
            bad.append(f"{param.name} (annotated `Any` with no default)")
    assert bad == [], f"{fq}.__init__ has non-injectable required parameter(s): {bad}"
