"""Optional StructureAdapter SPI (language-agnostic plugin interface)."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import msgspec


class BlockSpan(msgspec.Struct, frozen=True):
    repo_id: str
    path: str
    start_line: int
    end_line: int
    symbol_key: str | None = None


class BlockInfo(msgspec.Struct, frozen=True):
    opaque_kind: str
    name: str
    start_line: int
    end_line: int
    signature_range: tuple[int, int] | None = None
    child_ranges: tuple[tuple[int, int], ...] = ()


@runtime_checkable
class StructureAdapter(Protocol):
    name: str

    def parse_blocks(self, file_text: str, lang_hint: str | None = None) -> list[BlockInfo]: ...

    def resolve_symbol(self, symbol_key: str, snapshot_id: str) -> BlockSpan | None: ...

    def find_references(self, symbol_key: str, snapshot_id: str) -> list[BlockSpan]: ...


class NullStructureAdapter:
    """Default no-op adapter: path + line span + hashes only."""

    name = "null"

    def parse_blocks(self, file_text: str, lang_hint: str | None = None) -> list[BlockInfo]:
        return []

    def resolve_symbol(self, symbol_key: str, snapshot_id: str) -> BlockSpan | None:
        return None

    def find_references(self, symbol_key: str, snapshot_id: str) -> list[BlockSpan]:
        return []
