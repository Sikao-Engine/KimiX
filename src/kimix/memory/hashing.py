"""Language-agnostic content hashing & normalization (native-dispatched)."""

from __future__ import annotations

from typing import Any

from .native_bridge import memory_shim


def blob_hash(data: bytes) -> str:
    return str(memory_shim().blob_hash(data))


def range_hash(text: str, start_line: int, end_line: int) -> str:
    return str(memory_shim().range_hash(text, start_line, end_line))


def norm_hash(text: str, start_line: int, end_line: int) -> str:
    return str(memory_shim().norm_hash(text, start_line, end_line))


def embed_source_hash(
    title: str,
    trigger_text: str,
    symptom_or_goal: str,
    rule_or_approach: str,
    keywords: list[str],
    anchor_paths_symbols: list[str],
) -> str:
    from .native_bridge import memory_compat

    return str(
        memory_compat().embed_source_hash(
            title, trigger_text, symptom_or_goal, rule_or_approach, keywords, anchor_paths_symbols
        )
    )


def split_lines(text: str) -> list[str]:
    from .native_bridge import memory_compat

    return list(memory_compat().split_lines(text))


def canonical_json(value: Any) -> str:
    from .native_bridge import memory_compat

    return str(memory_compat().canonical_json(value))
