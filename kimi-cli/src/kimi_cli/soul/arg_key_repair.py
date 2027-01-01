"""Deterministic Stage-A argument key normalization before hooks/dedup/warnings (§15.5C).

Pure, non-mutating, key-order independent and idempotent (`notes == []` on a
second pass). Performs only explicit, schema-backed key canonicalization and
well-defined timeout unit/limit handling; value/type coercion stays in Pydantic
and kosong's fallback repairer.
"""

from __future__ import annotations

import math
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import regex as re
from pydantic import AliasChoices, BaseModel

from kimi_cli.tools.prompt_common import MAX_TIMEOUT_SECONDS

_CAMEL_BOUNDARY_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")

# Non-declared spellings -> candidate field names (first candidate present in
# alias_to_wkey wins). Declared field names/aliases never enter this branch.
_SYNONYM_SLOTS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("script", "shell_command", "bash_command", "powershell_command", "cmd"),
        ("cmd", "command"),
    ),
    (("work_dir", "working_directory", "workdir_path", "directory"), ("workdir", "cwd")),
    (("path", "file", "filename", "file_name", "filepath"), ("file_path",)),
    (("oldText", "oldString", "old_text", "old_str"), ("old_string",)),
    (("newText", "newString", "new_text", "new_str"), ("new_string",)),
    (("start_line",), ("offset",)),
    (("n_lines", "num_lines"), ("limit",)),
    (("query", "regex"), ("pattern",)),
    (("glob_pattern",), ("include",)),
)


@dataclass(frozen=True)
class StageAOutcome:
    arguments: dict[str, Any]
    notes: list[str] = field(default_factory=list)


def _camel_to_snake(s: str) -> str:
    s1 = _CAMEL_BOUNDARY_1.sub(r"\1_\2", s)
    return _CAMEL_BOUNDARY_2.sub(r"\1_\2", s1).lower()


def _field_validation_candidates(fname: str, finfo: Any) -> list[str]:
    out: list[str] = []
    val_alias = getattr(finfo, "validation_alias", None)
    if isinstance(val_alias, str):
        out.append(val_alias)
    elif isinstance(val_alias, AliasChoices):
        out.extend(c for c in val_alias.choices if isinstance(c, str))
    alias = getattr(finfo, "alias", None)
    if isinstance(alias, str):
        out.append(alias)
    out.append(fname)
    seen: set[str] = set()
    res: list[str] = []
    for x in out:
        if x and x not in seen:
            seen.add(x)
            res.append(x)
    return res


def _preferred_wire_key(
    fname: str, finfo: Any, wire_properties: Mapping[str, Any] | None
) -> str:
    cands = _field_validation_candidates(fname, finfo)
    if wire_properties is not None:
        for c in cands:
            if c in wire_properties:
                return c
    return cands[0]


def _has_custom_legacy_validator(model: type[BaseModel]) -> bool:
    return any(
        "_translate_legacy_shape" in vars(c) or "_normalize_legacy" in vars(c)
        for c in model.__mro__
    )


def _nested_model_type(annotation: Any) -> type[BaseModel] | None:
    if annotation is None:
        return None
    origin = typing.get_origin(annotation)
    if origin is None:
        return annotation if isinstance(annotation, type) and issubclass(annotation, BaseModel) else None
    for arg in typing.get_args(annotation):
        if isinstance(arg, type) and issubclass(arg, BaseModel):
            return arg
        found = _nested_model_type(arg)
        if found is not None:
            return found
    return None


def _timeout_ms_to_seconds(raw_ms: Any, max_timeout_seconds: int) -> tuple[Any, str]:
    """Convert numeric timeoutMs via ceil(ms/1000) clamped to [1, max]; keep other values for Pydantic."""
    if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool):
        try:
            if isinstance(raw_ms, int):
                # Exact integer ceil division without float overflow.
                secs = -((-raw_ms) // 1000)
            else:
                if not math.isfinite(raw_ms):
                    raise ValueError("non-finite timeoutMs")
                secs = math.ceil(raw_ms / 1000.0)
        except (OverflowError, ValueError):
            return (
                raw_ms,
                "Moved `timeoutMs` value unchanged to `timeout` for validation (non-finite value).",
            )
        capped = min(max_timeout_seconds, max(1, secs))
        if capped != secs:
            note = (
                f"Converted `timeoutMs`={raw_ms} ms to `{capped}` seconds "
                f"(capped at maximum {max_timeout_seconds}s; `timeout` unit is seconds)."
            )
        else:
            note = f"Converted `timeoutMs`={raw_ms} ms to `timeout`={capped} seconds."
        return capped, note
    return (
        raw_ms,
        "Converted `timeoutMs` key to `timeout` (value left unchanged for validation).",
    )


def normalize_arg_keys_stage_a(
    params_model: type[BaseModel],
    arguments: Any,
    *,
    wire_properties: Mapping[str, Any] | None = None,
    max_timeout_seconds: int = MAX_TIMEOUT_SECONDS,
) -> StageAOutcome:
    """Deterministic, non-mutating Stage-A key normalization before hooks/dedup/warnings.

    - Maps declared Python field names / secondary aliases to the field's preferred wire key
      (e.g. BashParams `cmd` -> `command`, EditParams `edit` -> `edits`) silently (no model note).
    - Maps non-declared synonyms / camelCase variants only when target field exists AND source key
      is NOT already declared for another field of this model. Emits model-visible notes.
    - Handles `timeoutMs` (ms) -> `timeout` (s) via math.ceil explicitly on models with a
      `timeout` field, and makes oversized `timeout` handling transparent.
    - Leaves unknown keys in place so `_unsupported_argument_keys` still reports them, and leaves
      before-validator shadow keys (`interactive`, `run_in_background`, todo/task legacy keys) intact.
    """
    if (
        not isinstance(arguments, dict)
        or not isinstance(params_model, type)
        or not issubclass(params_model, BaseModel)
        or params_model.model_config.get("extra") == "allow"
    ):
        return StageAOutcome(dict(arguments) if isinstance(arguments, dict) else {}, [])

    fields: dict[str, Any] = dict(params_model.model_fields)
    wkey_of: dict[str, str] = {
        fname: _preferred_wire_key(fname, finfo, wire_properties)
        for fname, finfo in fields.items()
    }
    # Two-pass alias map: canonical field names first so they always win over
    # secondary aliases, then alias / validation_alias members via setdefault.
    alias_to_wkey: dict[str, str] = {fname: wkey_of[fname] for fname in fields}
    for fname, finfo in fields.items():
        for cand in _field_validation_candidates(fname, finfo):
            alias_to_wkey.setdefault(cand, wkey_of[fname])

    has_custom_legacy = _has_custom_legacy_validator(params_model)
    wkey_to_fname = {wk: fname for fname, wk in wkey_of.items()}

    # plans[key] = (target wire key or None to keep original key, tier, note)
    plans: dict[str, tuple[str | None, int, str | None]] = {}
    timeout_wkey = wkey_of.get("timeout")
    timeout_handled_from_ms = False
    timeout_ms_note: str | None = None

    # Intercept timeoutMs BEFORE ordinary alias mapping (some models list timeoutMs
    # directly as a validation_alias of timeout without converting units).
    pre_assigned: dict[str, Any] = {}
    dropped_keys: set[str] = set()
    if timeout_wkey is not None and "timeoutMs" in arguments:
        dropped_keys.add("timeoutMs")
        raw_ms = arguments["timeoutMs"]
        if "timeout" in arguments or (timeout_wkey != "timeout" and timeout_wkey in arguments):
            timeout_ms_note = "Ignored `timeoutMs` because `timeout` was also provided (`timeout` in seconds takes precedence)."
        else:
            timeout_handled_from_ms = True
            value_ms, timeout_ms_note = _timeout_ms_to_seconds(raw_ms, max_timeout_seconds)
            pre_assigned[timeout_wkey] = value_ms

    for key in arguments:
        if key in dropped_keys:
            continue
        if key in alias_to_wkey:
            target = alias_to_wkey[key]
            if has_custom_legacy and key != target and key not in fields:
                # Preserve secondary alias spellings (e.g. TaskOutput `timeout_ms`)
                # for the model's own mode="before" validator to consume.
                plans[key] = (None, 3, None)
            else:
                tier = 0 if key == target else 1
                plans[key] = (target, tier, None)
            continue
        if not has_custom_legacy:
            matched_target: str | None = None
            for src_keys, cand_fields in _SYNONYM_SLOTS:
                if key in src_keys:
                    for cf in cand_fields:
                        if cf in alias_to_wkey:
                            matched_target = alias_to_wkey[cf]
                            break
                    if matched_target is not None:
                        break
            if matched_target is None:
                snake = _camel_to_snake(key)
                if snake != key and snake in alias_to_wkey:
                    matched_target = alias_to_wkey[snake]
            if matched_target is not None:
                plans[key] = (matched_target, 2, f"Renamed argument `{key}` to `{matched_target}`.")
                continue
        # Unrecognized keys stay in place for unsupported-key reporting or extra="forbid" cleanup.
        plans[key] = (None, 3, None)

    out: dict[str, Any] = {}
    notes: list[str] = []
    if timeout_ms_note is not None:
        notes.append(timeout_ms_note)
    out.update(pre_assigned)

    # Deterministic (tier, key) ordering makes output and notes key-order independent.
    for key in sorted(plans, key=lambda k: (plans[k][1], k)):
        target, _tier, note = plans[key]
        value = arguments[key]
        if target is None:
            out[key] = value
            continue
        if target in out:
            if out[target] != value:
                notes.append(f"Kept `{target}` and dropped conflicting duplicate argument `{key}`.")
            # Identical values deduplicate silently.
            continue

        # Recursively normalize nested BaseModel keys (e.g. items of `edits`).
        fname = target if target in fields else wkey_to_fname.get(target)
        finfo = fields.get(fname) if fname is not None else None
        if finfo is not None and isinstance(value, (dict, list)):
            nested_model = _nested_model_type(getattr(finfo, "annotation", None))
            if nested_model is not None:
                if isinstance(value, dict):
                    sub = normalize_arg_keys_stage_a(
                        nested_model, value, max_timeout_seconds=max_timeout_seconds
                    )
                    value = sub.arguments
                    notes.extend(sub.notes)
                elif isinstance(value, list):
                    new_items: list[Any] = []
                    for item in value:
                        if isinstance(item, dict):
                            sub = normalize_arg_keys_stage_a(
                                nested_model, item, max_timeout_seconds=max_timeout_seconds
                            )
                            new_items.append(sub.arguments)
                            notes.extend(sub.notes)
                        else:
                            new_items.append(item)
                    value = new_items
        out[target] = value
        if note is not None:
            notes.append(note)

    # Oversized `timeout` unit / cap transparency (unless already handled from timeoutMs).
    if timeout_wkey is not None and not timeout_handled_from_ms and timeout_wkey in out:
        t = out[timeout_wkey]
        if isinstance(t, (int, float)) and not isinstance(t, bool) and t > max_timeout_seconds:
            is_finite = math.isfinite(t) if isinstance(t, float) else True
            if not is_finite:
                pass  # Leave inf/nan for Pydantic to report.
            elif t >= 10000 and int(t) % 1000 == 0 and 1 <= int(t) // 1000 <= max_timeout_seconds:
                new_t = max(1, int(t) // 1000)
                out[timeout_wkey] = new_t
                notes.append(f"Converted `timeout`={t} (milliseconds) to `{new_t}` seconds (`timeout` unit is seconds).")
            else:
                out[timeout_wkey] = max_timeout_seconds
                notes.append(f"Capped `timeout` from `{t}` to maximum `{max_timeout_seconds}` seconds.")

    return StageAOutcome(out, list(dict.fromkeys(notes)))
