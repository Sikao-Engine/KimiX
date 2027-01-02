"""Dynamic ``# Tool guidance`` block built from first-class tool schemas.

The text carries rule-level shell and tool-unlock guidance derived strictly from
real wire parameter schemas (``tool.base.parameters``) of first-class tools only
— never second-class or deferred tool schemas — and never repeats parameter docs
already sent in the tool JSON schemas. Kept outside ``system_prompt._TEMPLATES``
so template budgets stay compact and dynamic strings are never passed through
``str.format``.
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
    """Build a compact, rule-level ``# Tool guidance`` block.

    ``first_class_schemas`` maps ``tool.name`` to ``tool.base.parameters`` for
    currently visible first-class tools only. Per-tool parameter docs for
    ``read``/``grep``/``edit``/``write`` are deliberately omitted because the
    wire tool JSON schemas already carry them on every request. ``shell_tool_obj``
    is the primary shell tool instance (or class), used only to read its
    ``timeout_promotes_to_background`` ClassVar capability flag.
    """
    lines: list[str] = [
        "# Tool guidance",
        "- Run independent tool calls in one turn for parallel execution; "
        "defer calls that depend on earlier results.",
    ]

    # Shell rule: only shell syntax, working-dir key and timeout/background
    # capability derived from the real shell schema and ClassVar flag.
    sh_tool = (
        shell_name
        if shell_name in first_class_schemas
        else next((c for c in ("pwsh", "bash") if c in first_class_schemas), None)
    )
    if sh_tool is not None:
        sh_schema = first_class_schemas.get(sh_tool) or {}
        sh_props = sh_schema.get("properties") or {}
        t_def = (sh_props.get("timeout") or {}).get("default", 30)
        if "workdir" in sh_props:
            wd_part = "`workdir` sets dir"
        elif "cwd" in sh_props:
            wd_part = "`cwd` sets dir"
        elif sh_tool == "pwsh":
            wd_part = "change dir via Set-Location <dir>;"
        else:
            wd_part = "change dir via cd <dir> &&"

        t_part = f"`timeout` default {t_def}s"
        promotes = (
            bool(getattr(shell_tool_obj, "timeout_promotes_to_background", False))
            if shell_tool_obj is not None
            else False
        )
        if promotes:
            t_part += ": running past timeout moves to background; poll via job_output"
        elif "mode" in sh_props:
            t_part += ': use mode="send" for background; poll via job_output'

        if sh_tool == "pwsh":
            lines.append(
                "- `pwsh` takes `command` (PowerShell: `$env:NAME`, `$null`/`Out-Null`, "
                f"`cmd /c` not `cmd //c`); {wd_part}; {t_part}."
            )
        else:
            lines.append(
                f"- `{sh_tool}` takes `command` (POSIX syntax); {wd_part}; {t_part}."
            )

    # Deferred tools unlock rule (name + tool_search syntax only, no schemas).
    if has_deferred_tools:
        lines.append(
            "- Deferred tools: unlock via tool_search(exact_name=...) first, "
            "then call them in a later turn."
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
