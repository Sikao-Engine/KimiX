"""kimix side of the dedicated background-compaction provider.

The core resolves a ``sub_providers`` role (default ``compaction``) through a
registered factory; :mod:`kimix.utils.compaction_provider` supplies it. These
tests pin the contract that matters for turns:

* no declared role -> ``None`` (compaction falls back to the interactive LLM);
* registration is idempotent and reversible;
* a broken provider config never raises out of the factory.
"""

from __future__ import annotations

from typing import Any

import pytest

import kimix.base as base
from kimix.utils import compaction_provider
from kimi_cli.soul import compaction_llm


@pytest.fixture(autouse=True)
def _isolate_registration() -> Any:
    """Never leak a registered factory into other tests."""
    compaction_provider.unregister_compaction_provider()
    yield
    compaction_provider.unregister_compaction_provider()


@pytest.fixture
def restore_sub_providers() -> Any:
    saved = list(base._default_sub_providers)
    yield
    base.set_default_sub_providers(saved)


def test_register_is_idempotent_and_reversible() -> None:
    assert compaction_provider.register_compaction_provider() is True
    assert compaction_provider.register_compaction_provider() is True
    # The core now resolves through the kimix factory.
    assert compaction_llm.resolve_compaction_llm("compaction") is None  # no role declared
    compaction_provider.unregister_compaction_provider()
    assert compaction_llm.resolve_compaction_llm("compaction") is None


def test_missing_role_returns_none(restore_sub_providers: Any) -> None:
    base.set_default_sub_providers([])
    assert compaction_provider.build_compaction_llm("compaction") is None
    assert compaction_provider.build_compaction_llm("researcher") is None


def test_declared_role_builds_an_llm(restore_sub_providers: Any) -> None:
    base.set_default_sub_providers(
        [
            {
                "role": "compaction",
                "model": "cheap-model",
                "type": "openai_legacy",
                "url": "http://127.0.0.1:1/v1",
                "api_key": "test-key",
                "max_context_size": 32_000,
                "max_tokens": 4_096,
            }
        ]
    )
    llm = compaction_provider.build_compaction_llm("compaction")
    assert llm is not None
    assert llm.max_context_size == 32_000
    assert llm.model_name == "cheap-model"
    # Resolution is cached by role: the core builds the LLM once per session.
    compaction_provider.register_compaction_provider()
    resolved = compaction_llm.resolve_compaction_llm("compaction")
    assert resolved is not None
    assert resolved.model_name == "cheap-model"
    assert resolved.max_context_size == 32_000
    assert compaction_llm.resolve_compaction_llm("compaction") is resolved


def test_broken_provider_config_is_failure_isolated(restore_sub_providers: Any) -> None:
    # A role entry that cannot be turned into a provider (missing url/model).
    base.set_default_sub_providers([{"role": "compaction", "model": "x"}])
    compaction_provider.register_compaction_provider()
    # Resolution never raises and degrades to the interactive LLM.
    assert compaction_llm.resolve_compaction_llm("compaction") is None
    failure = compaction_llm.resolution_failure("compaction")
    assert failure is None or isinstance(failure, str)


def test_off_role_disables_dedicated_provider(restore_sub_providers: Any) -> None:
    base.set_default_sub_providers(
        [
            {
                "role": "compaction",
                "model": "cheap-model",
                "type": "openai_legacy",
                "url": "http://127.0.0.1:1/v1",
                "api_key": "test-key",
                "max_context_size": 32_000,
            }
        ]
    )
    for role in ("off", "none", "interactive", ""):
        assert compaction_llm.resolve_compaction_llm(role) is None