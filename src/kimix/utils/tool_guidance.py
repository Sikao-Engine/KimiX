"""Dynamic ``# Tool guidance`` block built from first-class tool schemas.

The text is derived strictly from real wire parameter schemas
(``tool.base.parameters``) of first-class tools only — never second-class or
deferred tool schemas — so guidance never advertises stale defaults or hidden
parameters. Kept outside ``system_prompt._TEMPLATES`` so template budgets stay
compact and dynamic strings are never passed through ``str.format``.
"""

from __future__ import annotations

from typing import Any


def build_tool_guidance(
    *,
    first_class_schemas: dict[str, Any],
    shell_name: str | None,
    shell_tool_obj: Any = None,
    has_deferred_tools: bool = True,
) -> str:
    """Build the ``# Tool guidance`` block from first-class tool schemas.

    ``first_class_schemas`` maps ``tool.name`` to ``tool.base.parameters`` for
    currently visible first-class tools only. ``shell_tool_obj`` is the primary
    shell tool instance (or class), used only to read its
    ``timeout_promotes_to_background`` ClassVar capability flag.
    """
    lines: list[str] = ["# Tool guidance"]

    # 1. Parallel execution: one clear rule, only for independent calls.
    lines.append(
        "- Run independent tool calls in one turn for parallel execution; "
        "defer calls that depend on earlier results to the next turn."
    )

    # 2. read
    if "read" in first_class_schemas:
        lines.append(
            "- `read`: pass `file_path` (alias `path`), non-zero `offset` (1-based, negative = from end), `limit`. "
            "Reads files only, not directories."
        )

    # 3. grep: inspect real schema default of output_mode.
    if "grep" in first_class_schemas:
        gschema = first_class_schemas.get("grep") or {}
        gprops = gschema.get("properties") or {}
        gdef = (gprops.get("output_mode") or {}).get("default")
        if gdef == "content":
            lines.append(
                "- `grep`: default `content` mode gives lines grouped by file; "
                "narrow with `path` or `include` (file glob). No matches returns `No matches found`."
            )
        else:
            lines.append(
                "- `grep`: `pattern` (ripgrep regex), `include` (file glob, alias `glob`); "
                'default `output_mode` is `files_with_matches` — pass `"content"` for lines.'
            )

    # 4. edit: detect the canonical 4-param contract vs legacy multi-key schema.
    if "edit" in first_class_schemas:
        eschema = first_class_schemas.get("edit") or {}
        eprops = set(eschema.get("properties") or {})
        ereq = set(eschema.get("required") or [])
        if (
            {"file_path", "old_string", "new_string"} <= eprops
            and {"file_path", "old_string", "new_string"} <= ereq
            and "edits" not in eprops
        ):
            lines.append(
                "- `edit`: `file_path`, `old_string` (without `read`'s `<line>: ` prefix), `new_string`; "
                "must match once unless `replace_all=true`; miss or multiple matches never write."
            )
        else:
            lines.append(
                "- `edit`: `file_path` + `old_string`/`new_string` (or `edits`); "
                "`match_mode` belongs in `edits` items (default `fuzzy`, not top-level). "
                "Add context for a unique match or set `replace_all=true`."
            )

    # 5. write: only mention mode="append" when mode is visible in schema.
    if "write" in first_class_schemas:
        wschema = first_class_schemas.get("write") or {}
        wprops = wschema.get("properties") or {}
        if "mode" in wprops:
            lines.append(
                '- `write(file_path, content)` creates parent dirs and overwrites whole files; '
                'use `mode="append"` to append, `edit` for targeted edits.'
            )
        else:
            lines.append(
                "- `write(file_path, content)` creates parent dirs and overwrites whole files verbatim; "
                "use `edit` for partial changes."
            )

    # 6. Primary shell: derive workdir/cwd keys and timeout default from schema.
    sh_tool = (
        shell_name
        if shell_name in first_class_schemas
        else next((c for c in ("pwsh", "bash") if c in first_class_schemas), None)
    )
    if sh_tool is not None:
        sh_schema = first_class_schemas.get(sh_tool) or {}
        sh_props = sh_schema.get("properties") or {}
        t_def = (sh_props.get("timeout") or {}).get("default", 30)
        has_workdir_key = "workdir" in sh_props
        has_cwd_key = "cwd" in sh_props
        if sh_tool == "pwsh":
            wd_part = (
                "`workdir` (alias `cwd`)"
                if has_workdir_key
                else ("`cwd` (alias `workdir`)" if has_cwd_key else None)
            )
            if wd_part:
                lines.append(
                    "- `pwsh` takes `command` (PowerShell: `$env:NAME`, `$null`/`Out-Null`, `cmd /c` not `cmd //c`), "
                    f"{wd_part} and `timeout` (seconds, default {t_def})."
                )
            else:
                lines.append(
                    "- `pwsh` takes `command` (PowerShell: `$env:NAME`, `$null`/`Out-Null`, `cmd /c` not `cmd //c`) "
                    f"and `timeout` (seconds, default {t_def}); change dir via `Set-Location <dir>; ...`."
                )
        else:
            if has_workdir_key or has_cwd_key:
                key = "workdir" if has_workdir_key else "cwd"
                lines.append(
                    f"- `bash` takes `command` (POSIX syntax) and `timeout` (seconds, default {t_def}); "
                    f"`{key}` sets this call's directory."
                )
            else:
                lines.append(
                    f"- `bash` takes `command` (POSIX syntax) and `timeout` (seconds, default {t_def}); "
                    "no `workdir` parameter, so use `cd <dir> && ...`."
                )

        # 7. Background / timeout behavior from the shell ClassVar capability flag.
        promotes = (
            bool(getattr(shell_tool_obj, "timeout_promotes_to_background", False))
            if shell_tool_obj is not None
            else False
        )
        if promotes:
            lines.append(
                "- Commands still running at `timeout` move to background; "
                "check with `job_output(job_id=..., wait=true)` instead of rerunning."
            )
        elif "mode" in sh_props:
            lines.append(
                '- Start background commands with `mode="send"` and check them '
                "with `job_output(job_id=..., wait=true)`."
            )

    # 8. Deferred tools unlock rule (name + tool_search syntax only, no schemas).
    if has_deferred_tools:
        lines.append(
            "- Deferred tools (including `skill` when deferred) must be unlocked "
            "with `tool_search(exact_name=...)`, then called directly in a later turn "
            "with the returned schema, never in the same batch as `tool_search`."
        )

    return "\n".join(lines)


def resolve_first_class_shell_and_schemas(
    runtime: Any,
) -> tuple[dict[str, Any], str, Any | None, bool]:
    """Resolve ``(first_class_schemas, shell_name, shell_tool_obj, has_deferred)``.

    Prefers the session's real ``KimiToolset`` (attached by ``load_agent`` on
    ``runtime._kx_toolset`` or reachable via ``runtime.agent.toolset``) and reads
    only first-class ``tool.parameters``. Falls back to schemas generated from
    the builtin tool ``Params`` classes when no real toolset is attached (e.g.
    lightweight unit-test runtimes).
    """
    toolset = getattr(runtime, "_kx_toolset", None) or getattr(
        getattr(runtime, "agent", None), "toolset", None
    )
    import sys

    args = getattr(runtime, "builtin_args", None)
    ks = getattr(args, "KIMI_SHELL", None)
    if ks in ("bash", "pwsh"):
        fallback_shell = ks
    else:
        # With no explicit KIMI_SHELL and no toolset attached (unit-test stub
        # runtimes), default to the platform/OS primary shell.
        kimi_os = getattr(args, "KIMI_OS", None)
        is_windows = (
            kimi_os == "Windows"
            if isinstance(kimi_os, str) and kimi_os
            else sys.platform == "win32"
        )
        fallback_shell = "pwsh" if is_windows else "bash"

    from kimi_cli.soul.toolset import KimiToolset

    if isinstance(toolset, KimiToolset):
        first_class_schemas: dict[str, Any] = {
            t.name: t.parameters for t in toolset.tools
        }
        if "pwsh" in first_class_schemas and "bash" not in first_class_schemas:
            shell_name = "pwsh"
        elif "bash" in first_class_schemas and "pwsh" not in first_class_schemas:
            shell_name = "bash"
        else:
            pref: str | None = None
            try:
                from kimi_cli.utils.environment import (
                    resolve_effective_shell_preference,
                )

                pref = resolve_effective_shell_preference(runtime)
            except Exception:
                pref = None
            if not pref:
                pref = str(getattr(runtime, "agent_spec_shell", None) or "").strip().lower()
            cand: str | None = None
            if pref in ("powershell", "pwsh"):
                cand = "pwsh"
            elif pref == "bash":
                cand = "bash"
            elif ks in ("bash", "pwsh"):
                cand = ks
            if cand in first_class_schemas:
                shell_name = cand
            elif "bash" in first_class_schemas:
                shell_name = "bash"
            elif "pwsh" in first_class_schemas:
                shell_name = "pwsh"
            else:
                shell_name = cand if cand in ("bash", "pwsh") else fallback_shell
        shell_tool_obj = toolset.find(shell_name)
        has_deferred = bool(toolset.deferred_tools) and (
            toolset.find("tool_search") is not None
        )
        return first_class_schemas, shell_name, shell_tool_obj, has_deferred

    # Fallback for stub runtimes without a real KimiToolset: derive defaults
    # straight from the real Params classes so feature detection stays honest.
    from kimi_cli.tools.file import EditFile, Grep, ReadFile, WriteFile
    from kimi_cli.tools.file.bash import Bash, Powershell
    from kosong.tooling import _parameters_schema

    first_class_schemas = {
        "read": _parameters_schema(ReadFile.params),
        "edit": _parameters_schema(EditFile.params),
        "write": _parameters_schema(WriteFile.params),
        "grep": _parameters_schema(Grep.params),
    }
    shell_name = fallback_shell
    if shell_name == "pwsh":
        first_class_schemas["pwsh"] = _parameters_schema(Powershell.params)
        shell_tool_obj = Powershell
    else:
        shell_name = "bash"
        first_class_schemas["bash"] = _parameters_schema(Bash.params)
        shell_tool_obj = Bash
    return first_class_schemas, shell_name, shell_tool_obj, True
