"""Output-side enhancements for the shell tool family.

Pure functions only: no tool imports (import-cycle safe).

Provides:

- :func:`interpret_exit_code` — explain what a non-zero exit code means for
  well-known commands (grep "no matches" is normal, etc.).
- :func:`is_expected_exit` — decide whether a non-zero exit code is the normal,
  expected outcome for a command (grep "no matches", diff "files differ", a
  truncated pipeline), so shell tools report it as an informative success
  instead of a hard failure with retry guidance.
- :func:`annotate_failure` — a single actionable hint for common failure
  signatures in command output (command not found, missing file, missing
  Python module, permission denied).
- :func:`shell_exit_hint` / :func:`shell_failure_hint` — explain exit codes
  chosen by bash / pwsh itself (syntax error, not-found, signal, PowerShell's
  generic 1 and usage 64) rather than by the invoked program, and merge that
  with :func:`annotate_failure`.
- :func:`redact_sensitive_output` — mask credentials (JWT, PEM keys, API
  tokens, auth headers, URL userinfo, ``password=`` assignments) so secrets
  never reach the model or the export pipeline.  The implementation moved to
  :mod:`kimi_cli.tools.security`; this module re-exports it for compatibility.

The pure-Python algorithm for each function lives once, in the canonical
``kimix_native.tools`` shim (``_compat_*`` fallbacks).  This module keeps the
public API and the native fast-path dispatch and delegates the pure-Python
fallback to the shim.
"""

from types import ModuleType
from typing import cast

from kimi_cli.native_loader import (
    get_compat as _native_get_compat,
)
from kimi_cli.native_loader import (
    get_module as _native_get_module,
)
from kimi_cli.native_loader import (
    use_native as _native_use_native,
)

# Resolved once at import time (stable runtime: result never changes).
_NATIVE_TOOLS = _native_get_module("tools")
# Pure-Python reference implementation (canonical copy lives in the shim);
# resolved lazily to avoid an import-time dependency on the shim package.
_COMPAT_TOOLS: ModuleType | None = None


def _compat_tools() -> ModuleType | None:
    global _COMPAT_TOOLS
    if _COMPAT_TOOLS is None:
        _COMPAT_TOOLS = _native_get_compat("tools")
    return _COMPAT_TOOLS

__all__ = [
    "annotate_failure",
    "classify_exit",
    "interpret_exit_code",
    "is_expected_exit",
    "is_simple_search",
    "redact_sensitive_output",
    "shell_exit_hint",
    "shell_failure_hint",
]


def interpret_exit_code(command: str, exit_code: int | None) -> str | None:
    """Explain a non-zero exit code for well-known commands.

    Returns ``None`` for exit 0 / unknown exit codes, or when the meaning is
    not special.  The caller keeps ``ToolError`` semantics; this only enriches
    the message.
    """
    return classify_exit(command, exit_code)[1]


def classify_exit(command: str, exit_code: int | None) -> tuple[str | None, str | None]:
    """Return the expected-exit reason and the human-readable explanation."""
    if exit_code is None or exit_code == 0:
        return None, None
    # An older installed shim cannot attribute compound exits. Preserve
    # errors in that case rather than applying the skipped tail's meaning.
    classify = getattr(_compat_tools(), "classify_exit", None)
    if classify is None:
        return None, None
    return cast(tuple[str | None, str | None], classify(command, exit_code))


def is_simple_search(command: str) -> bool:
    """True for a standalone search whose 0/1 exit can be used as an assertion."""
    check = getattr(_compat_tools(), "is_simple_search", None)
    return check is not None and bool(check(command))


def is_expected_exit(command: str, exit_code: int | None) -> bool:
    """Return True when *exit_code* is a normal, expected outcome for *command*.

    Covers grep/diff/test/find exit 1 ("no matches", "files differ", …) and
    SIGPIPE (141) inside a pipeline (``producer | head`` truncation).  Shell
    tool implementations use this to report such commands as an informative success instead of
    a hard failure — previously a grep that simply found nothing was surfaced
    as ``failed ... Edit the saved script and run it again``, which misled the
    agent into retrying a command that ran exactly as intended.
    """
    return classify_exit(command, exit_code)[0] is not None


def annotate_failure(output: str, command: str, exit_code: int | None) -> str | None:
    """Return a single actionable hint for a failed command, or ``None``.

    Scans the first ``min(len(output), 4000)`` characters case-insensitively.
    The *command* argument is kept for signature compatibility (hints are
    output-driven today) and future per-command rules.
    """
    if not output:
        return None
    if _native_use_native("TOOLS") and _NATIVE_TOOLS is not None and output.isascii():
        hint = _NATIVE_TOOLS.annotate_failure(output, command, exit_code)
    else:
        tools = _compat_tools()
        hint = tools._compat_annotate_failure(output, command, exit_code) if tools else None
    return _sanitize_module_hint(hint)


import regex as _re

_PIP_HINT_RE = _re.compile(
    r"Install it \(e\.g\. `pip install [^`]+`\) or check the environment\."
)


def _sanitize_module_hint(hint: str | None) -> str | None:
    """Drop the blind ``pip install`` suggestion from the missing-module hint.

    The shell hint cannot know whether the module is a local workspace file
    (e.g. ``solution.py``) or a third-party package, so recommending a bare
    ``pip install <name>`` sends the model after a non-existent PyPI package.
    Both the native and pure-Python paths produce the same wording, so this
    post-filter keeps them byte-identical.
    """
    if not hint or "pip install" not in hint:
        return hint
    return _PIP_HINT_RE.sub(
        "Check the import path / PYTHONPATH, or install it into the interpreter the project uses.",
        hint,
    )


def shell_exit_hint(
    tool: str, command: str, exit_code: int | None, output: str
) -> str | None:
    """Explain an exit code that the *shell* chose, not the invoked program.

    Bash: 126 (found but not executable), 127 (not found / ``set -u`` abort),
    2 (syntax error or builtin misuse), 128+N (killed by signal N), and the
    Git-Bash ``N<<8`` spelling of a killed top-level shell.  PowerShell: 1
    (parse error / terminating error / command not found), 64 (bad pwsh
    command line), 4294967295 (``exit -1`` as an unsigned 32-bit code).

    Pure Python on purpose: the compiled kernel predates the rule (the same
    reason the SIGPIPE and doubled-slash rules are decided here).  Returns
    ``None`` when the code is ordinary or the output does not disambiguate it.
    """
    if exit_code is None or exit_code == 0:
        return None
    tools = _compat_tools()
    if tools is None:
        return None
    return cast(str | None, tools._compat_shell_exit_hint(tool, command, exit_code, output))


def shell_failure_hint(
    tool: str, command: str, exit_code: int | None, output: str
) -> str | None:
    """Combine :func:`annotate_failure` with :func:`shell_exit_hint`.

    The output-specific hint (missing file, module, permission) comes first;
    the shell-code explanation follows.  Duplicates are removed.
    """
    hints = (
        annotate_failure(output, command, exit_code),
        shell_exit_hint(tool, command, exit_code, output),
    )
    unique: list[str] = []
    for hint in hints:
        if hint and hint not in unique:
            unique.append(hint)
    return " ".join(unique) if unique else None


from kimi_cli.tools.security import (  # noqa: E402 -- deliberately a late import
    redact_sensitive_output as redact_sensitive_output,  # noqa: F401, E402
)
