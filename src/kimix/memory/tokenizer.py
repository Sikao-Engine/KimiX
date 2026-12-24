"""Identifier and CJK/Unicode bigram+trigram tokenization (native-dispatched)."""

from __future__ import annotations

from .native_bridge import memory_shim


def identifier_tokens(text: str) -> list[str]:
    return list(memory_shim().identifier_tokens(text))


def ngram_tokens(text: str) -> list[str]:
    return list(memory_shim().ngram_tokens(text))


def build_word_match_query(query: str, keywords: list[str] | None = None) -> str:
    return str(memory_shim().build_word_match_query(query, keywords))


def build_ngram_match_query(query: str) -> tuple[str, str]:
    res = memory_shim().build_ngram_match_query(query)
    return str(res[0]), str(res[1])


def like_pattern(query: str) -> str:
    return str(memory_shim().like_pattern(query))


def body_text_for_indexing(kind: str, body: dict[str, object]) -> str:
    """Flatten structured body fields into searchable plain text."""
    parts: list[str] = []
    for key in sorted(body.keys()):
        val = body[key]
        if isinstance(val, str):
            parts.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    for sub in sorted(item.keys()):
                        if isinstance(item[sub], str):
                            parts.append(item[sub])
    return " ".join(parts)
