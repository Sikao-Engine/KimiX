"""Regression tests pinning ``uv.lock`` against the configured package index.

``uv`` treats an out-of-date lockfile as fatal for ``--locked`` / ``--frozen``
and silently re-resolves for plain ``uv run``.  When ``pyproject.toml`` declares
a ``[[tool.uv.index]]`` default that differs from the registry recorded inside
``uv.lock`` (or when that mirror is unreachable, e.g. returning HTTP 403), every
``uv run ...`` invocation in the repo dies during resolution::

    No solution found when resolving dependencies ...
    hint: An index (https://mirrors.aliyun.com/pypi/simple/) returned a 403
          Forbidden error.

That happened after ``uv.lock`` was regenerated against PyPI while
``pyproject.toml`` still pinned the Aliyun mirror as the default index.  These
tests keep the two in sync.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PYPI_REGISTRY = "https://pypi.org/simple"


def _load_pyproject() -> dict[str, Any]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)


def _load_lock() -> dict[str, Any]:
    with (REPO_ROOT / "uv.lock").open("rb") as fh:
        return tomllib.load(fh)


def _norm(url: str) -> str:
    return url.rstrip("/")


def _lock_registries(lock: dict[str, Any]) -> set[str]:
    registries: set[str] = set()
    for package in lock.get("package", []):
        source = package.get("source") or {}
        registry = source.get("registry")
        if registry:
            registries.add(_norm(registry))
    return registries


def _default_index_urls(pyproject: dict[str, Any]) -> list[str]:
    indexes = pyproject.get("tool", {}).get("uv", {}).get("index", [])
    return [_norm(index["url"]) for index in indexes if index.get("default") is True]


def test_lockfile_records_exactly_one_registry() -> None:
    registries = _lock_registries(_load_lock())
    assert registries, "uv.lock records no package registry at all"
    assert len(registries) == 1, f"uv.lock mixes registries: {sorted(registries)}"


def test_default_index_matches_lockfile_registry() -> None:
    """A ``[[tool.uv.index]] default = true`` override must match uv.lock.

    Otherwise ``uv lock --check`` / ``uv sync --locked`` fail and every
    ``uv run`` has to re-resolve against an index the lock was not built from.
    """
    registries = _lock_registries(_load_lock())
    assert len(registries) == 1, f"uv.lock mixes registries: {sorted(registries)}"
    lock_registry = next(iter(registries))

    default_indexes = _default_index_urls(_load_pyproject())
    if not default_indexes:
        assert lock_registry == DEFAULT_PYPI_REGISTRY, (
            f"pyproject.toml declares no default uv index, so uv resolves against "
            f"{DEFAULT_PYPI_REGISTRY!r}, but uv.lock was resolved from {lock_registry!r}"
        )
        return
    for url in default_indexes:
        assert url == lock_registry, (
            f"pyproject.toml pins default uv index {url!r} but uv.lock was resolved "
            f"from {lock_registry!r}; remove the index override or re-lock against it"
        )
