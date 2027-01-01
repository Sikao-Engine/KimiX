"""Shared tool-description / param-description helpers for shell+python tools.

Single source of truth for the param ``Field`` factories and the input
validators previously hand-written in the Bash, Powershell, Python and Run
tools, plus the alias-prose helper (``accepts_alias_text``) used across the
whole builtin tool list.

Generic conventions (head+tail fold, output dedup, ``rtk`` usage, parameter
aliases, ``wait_for_pattern`` semantics, ``timeout`` ranges, working-directory
rules) live once in ``kimi-cli/src/kimi_cli/agents/default/system.md`` under
"# Tool Conventions"; per-tool param descriptions stay minimal because the
conventions block travels with every request.
"""

from typing import Any

from pydantic import Field, model_validator

__all__ = [
    "accepts_alias_text",
    "MAX_TIMEOUT_SECONDS",
    "timeout_field",
    "max_lines_field",
    "wait_for_pattern_field",
    "task_id_field",
    "mode_field",
    "normalize_mode_validator",
    "shell_cmd_required_validator",
]


def accepts_alias_text(*names: str, word: bool = True) -> str:
    """Return the "Accepts `a` or `b`." prose for a parameter with aliases.

      ``names`` are the accepted spellings in canonical-first order, e.g.
      ``accepts_alias_text("cmd", "command")``.  With three or more names the
      last two are joined with "or" (e.g. ``path | file_path | filename``).  ``word``
    controls the " parameter" suffix (tool descriptions vs param fields).
    Delegates to ``kosong.tooling.alias_note`` so every tool (kimix *and*
    kimi-cli) shares one implementation.
    """
    from kosong.tooling import alias_note

    return alias_note(*names, word=word)


# ── param field factories (return pydantic Field) ────────────────────────

#: Single cap (seconds) for every ``timeout`` parameter of the long-running
#: tools — ``bash`` / ``pwsh`` / ``python`` / ``Run`` (via ``timeout_field``)
#: and ``job_output`` (which imports it for its ``le=`` bound).  Keeping one
#: constant means the schema maximum can never drift between the tools.
MAX_TIMEOUT_SECONDS = 1200


def timeout_field() -> Field:
    """``timeout``: seconds, default 30, capped at ``MAX_TIMEOUT_SECONDS``.

    The concrete range is serialized in the schema (``ge=1`` /
    ``le=MAX_TIMEOUT_SECONDS``), so the description stays unit-only.
    """
    return Field(
        default=30,
        ge=1,
        le=MAX_TIMEOUT_SECONDS,
        description="Timeout in seconds.",
    )


def max_lines_field() -> Field:
    """``max_lines``: head+tail fold cap, default unlimited (fold in conventions)."""
    return Field(default=None, ge=3, description="Max lines to return. None = unlimited.")


def wait_for_pattern_field() -> Field:
    """``wait_for_pattern``: regex to wait on (semantics in tool conventions)."""
    return Field(default=None, description="Pattern to wait for in the tool output.")


def task_id_field(payload: str = "cmd", tail: str = "") -> Field:
    """``task_id``: resume-session param; ``payload`` is the stdin carrier name.

    Bash/Powershell pass ``"cmd"``, Python passes ``"code"`` (optionally with
    a short ``tail`` describing what sending instead of executing means), Run
    passes ``"command"``.
    """
    description = f"Continue existing session. When set, sends '{payload}' to stdin."
    if tail:
        description = description[:-1] + f" instead of {tail}."
    return Field(default=None, description=description)


def mode_field(
    *,
    execute_desc: str,
    send_desc: str,
    interactive_desc: str | None = None,
) -> Field:
    """``mode`` field with per-tool wording.

    Deprecated ``run``/``background`` mode aliases and the legacy boolean
    flags (``interactive``, ``run_in_background``) are normalized silently by
    ``normalize_mode_validator``, so they are not documented here.
    """
    parts = [f"'execute': {execute_desc}", f"'send': {send_desc}"]
    if interactive_desc:
        parts.append(f"'interactive': {interactive_desc}")
    return Field(default="execute", description=" ".join(parts))


# ── shared validators ────────────────────────────────────────────────────

def normalize_mode_validator(data: dict) -> dict:
    """Convert deprecated boolean flags and mode aliases to canonical names.

    The boolean spellings are legacy input shapes only: they are NOT declared
    schema fields any more (``mode`` is the single canonical switch).  They
    stay accepted so old transcripts / model habits keep working:

    * ``run_in_background=True`` -> ``mode='send'``
    * ``interactive=True`` -> ``mode='interactive'``
    * ``mode='run'|'background'`` -> ``mode='execute'|'send'``

    ``interactive`` wins over ``run_in_background`` when both are sent.
    """
    if isinstance(data, dict):
        if data.get("run_in_background", False):
            data["mode"] = "send"
        if data.get("interactive", False):
            data["mode"] = "interactive"
        if "mode" in data:
            if data["mode"] == "run":
                data["mode"] = "execute"
            elif data["mode"] == "background":
                data["mode"] = "send"
    return data


def shell_cmd_required_validator(field: str = "cmd"):
    """Return a ``model_validator(mode="after")`` enforcing shell input rules.

    Byte-identical behavior to the pre-refactor ``BashParams._validate_cmd`` /
    ``PowershellParams._validate_cmd``: the input (``cmd``) must be non-empty
    when executing, and must be present whenever a session is continued via
    ``task_id``.
    """

    def _validate(self: Any) -> Any:
        value = getattr(self, field)
        task_id = getattr(self, "task_id", None)
        # Always report the wire schema key ("command"), never a Python-only
        # attribute name like "cmd" that is not in the tool's JSON schema.
        if self.mode == "execute" and not value and task_id is None:
            raise ValueError(
                "command cannot be empty when mode='execute' and no task_id"
            )
        if task_id is not None and not value:
            raise ValueError(
                "command cannot be empty when continuing a session via task_id"
            )
        return self

    return model_validator(mode="after")(_validate)
