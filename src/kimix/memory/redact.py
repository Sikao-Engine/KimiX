"""Deterministic secret/credential redaction (native-dispatched)."""

from __future__ import annotations

from typing import Any

from .native_bridge import memory_compat, memory_shim


def redact_secrets(text: str) -> str:
    return str(memory_shim().redact_secrets(text))


def redact_value(value: Any) -> Any:
    return memory_compat().redact_value(value)


__all__ = ["redact_secrets", "redact_value"]
