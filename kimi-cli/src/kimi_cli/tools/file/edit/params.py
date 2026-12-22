"""Parameter models for the multi-mode edit tool."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from kosong.tooling import alias_note

EditMode = Literal["replace", "sloppy"]


class ReplaceEditItem(BaseModel):
    """A single literal replace edit."""

    model_config = {"populate_by_name": True}

    old: str = Field(
        alias="old_string",
        description="String to replace. " + alias_note("old", "old_string", word=False),
    )
    new: str = Field(
        alias="new_string",
        description="Replacement text. " + alias_note("new", "new_string", word=False),
    )
    replace_all: bool = Field(
        default=False,
        description="Replace all occurrences. When False, only the first occurrence is replaced.",
    )
    max_replacements: int | None = Field(
        default=None,
        ge=1,
        description="Maximum number of occurrences to replace when replace_all=True. "
        "None means unlimited.",
    )
    match_mode: Literal["exact", "fuzzy"] = Field(
        default="fuzzy",
        description="'fuzzy' (default): Use fuzzy matching when exact match fails "
        "(may match similar text). 'exact': Only replace literal matches of `old`.",
    )


class EditParams(BaseModel):
    """Parameters for the multi-mode edit tool."""

    model_config = {"populate_by_name": True}

    mode: Literal["auto", "replace", "sloppy"] = Field(
        default="auto",
        description="Edit mode. 'auto' detects the mode from the payload shape.",
    )

    file_path: str | None = Field(
        default=None,
        validation_alias=AliasChoices("file_path", "path"),
        description="Path to edit. " + alias_note("file_path", "path", word=False),
    )

    edit: ReplaceEditItem | list[ReplaceEditItem] | None = Field(
        default=None,
        alias="edits",
        description="One or more literal replace edits. "
        + alias_note("edit", "edits", word=False),
    )

    old_string: str | None = Field(
        default=None,
        description="Literal text to replace. Single-edit shorthand for `edit`.",
    )
    new_string: str | None = Field(
        default=None,
        description="Literal replacement text. Single-edit shorthand for `edit`.",
    )
    replace_all: bool = Field(
        default=False,
        description="Replace all matches. Only used with the single-edit shorthand.",
    )

    input: str | None = Field(
        default=None,
        description="Input text for sloppy mode.",
    )

    justification: str | None = Field(
        default=None,
        description="Optional reason shown to the user in the approval prompt for this edit.",
    )
    allow_conflicts: bool = Field(
        default=False,
        description="Allow editing files that contain unresolved conflict markers.",
    )
    allow_auto_generated: bool = Field(
        default=False,
        description=(
            "Allow editing files that appear to be auto-generated "
            "(opt-out of the auto-generated-file guard)."
        ),
    )

    expected_hash: str | None = Field(
        default=None,
        description=(
            "Optional xxh64 content hash of the current file (as shown by "
            "`read` / snapshot tags). When provided and the on-disk content no "
            "longer matches, the edit is rejected as a stale version before "
            "modifying anything."
        ),
    )
    expected_sha256: str | None = Field(
        default=None,
        description=(
            "Optional sha256 hex digest of the current file content. Rejects "
            "the edit as stale when it no longer matches on-disk content."
        ),
    )
    patch_id: str | None = Field(
        default=None,
        description=(
            "Optional idempotency key: repeating a patch_id that already "
            "committed successfully in this session returns success without "
            "re-applying the edit."
        ),
    )

    connect: bool = Field(
        default=True,
        description=(
            "Query the session server (e.g. an LSP bridge sub-process) before "
            "this operation and include its reply as extra information in the "
            "result message. Set false to skip."
        ),
    )

    # Internal: resolved mode populated by model_validator.  SkipJsonSchema keeps
    # it out of the advertised params schema (exclude=True only hides it from
    # model_dump()); it is still a field the validators set and tests read.
    resolved_mode: SkipJsonSchema[EditMode | None] = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def _normalize_single_edit(cls, data: Any) -> Any:
        """Build the `edit` list from top-level old_string/new_string shorthand."""
        if not isinstance(data, dict):
            return data
        if (
            "edit" not in data
            and "edits" not in data
            and (data.get("old_string") is not None or data.get("new_string") is not None)
        ):
                data = {
                    **data,
                    "edit": [
                        {
                            "old_string": data.get("old_string", ""),
                            "new_string": data.get("new_string", ""),
                            "replace_all": data.get("replace_all", False),
                        }
                    ],
                }
        return data

    @field_validator("edit", mode="before")
    @classmethod
    def _normalize_edit(cls, v: Any) -> Any:
        """Auto-wrap a single edit dict into a list of replace edits."""
        if isinstance(v, dict):
            return [cls._coerce_edit(v)]
        if isinstance(v, list):
            return [cls._coerce_edit(item) for item in v]
        if isinstance(v, ReplaceEditItem):
            return [v]
        return v

    @classmethod
    def _coerce_edit(cls, item: Any) -> ReplaceEditItem:
        if isinstance(item, ReplaceEditItem):
            return item
        if isinstance(item, dict):
            return ReplaceEditItem.model_validate(item)
        raise ValueError(f"Invalid edit item: {item!r}")

    @model_validator(mode="after")
    def _resolve_mode(self) -> EditParams:
        """Resolve auto-detected mode and validate payload shape."""
        raw_mode = self.mode
        if raw_mode != "auto":
            normalized = normalize_edit_mode(raw_mode)
            if normalized is None:
                raise ValueError(f"Invalid edit mode: {raw_mode}")
            self.resolved_mode = normalized
        else:
            self.resolved_mode = detect_mode(self)
        return self


def normalize_edit_mode(raw: str) -> EditMode | None:
    """Normalize a user-provided mode string to a canonical EditMode."""
    if not raw:
        return None
    key = raw.lower().replace("-", "_").replace(" ", "_")
    mapping: dict[str, EditMode] = {
        "replace": "replace",
        "sloppy": "sloppy",
    }
    return mapping.get(key)


def detect_mode(params: EditParams) -> EditMode:
    """Detect edit mode from the payload shape."""
    if params.input:
        first_non_blank = ""
        for line in params.input.splitlines():
            stripped = line.strip()
            if stripped:
                first_non_blank = stripped
                break
        if first_non_blank.startswith("§"):
            return "sloppy"
    edits = params.edit
    if params.old_string is not None or params.new_string is not None:
        return "replace"
    if edits is not None:
        return "replace"
    raise ValueError(
        "Could not determine edit mode. Supported payloads: "
        "replace ({file_path, old_string, new_string}), "
        "sloppy ({input: '§path ...'})."
    )
