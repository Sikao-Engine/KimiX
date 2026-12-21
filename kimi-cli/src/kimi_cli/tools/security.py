"""Shared security primitives for tool execution (pure, import-cycle safe).

This module is the single home for three helpers that the shell family and
the Python tool both rely on:

- :func:`scrub_child_env` — build a child-process environment that cannot
  leak credentials from the parent environment.
- :func:`redact_sensitive_output` — mask credentials (JWT, PEM keys, API
  tokens, auth headers, URL userinfo, ``password=`` assignments) so secrets
  never reach the model or the export pipeline.
- :func:`validate_workdir` — reject control characters and shell
  metacharacters in a user-supplied working directory.

The pure-Python algorithm for each helper lives once, in the canonical
``kimix_native.tools`` shim (``_compat_*`` fallbacks).  This module keeps the
public API and the native fast-path dispatch and delegates the pure-Python
fallback to the shim, so there is exactly one copy of each algorithm.
"""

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
_COMPAT_TOOLS = None


def _compat_tools():
    global _COMPAT_TOOLS
    if _COMPAT_TOOLS is None:
        _COMPAT_TOOLS = _native_get_compat("tools")
    return _COMPAT_TOOLS

__all__ = [
    "redact_sensitive_output",
    "scrub_child_env",
    "validate_workdir",
]


def scrub_child_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of *env* with credential-looking variables removed.

    A variable is kept when its uppercased name starts with one of the safe
    prefixes (``PATH``, ``HOME``, ``VIRTUAL_ENV``, ``KIMIX_*``, ``SSH_*``,
    ``UV_*``, ...).  Otherwise it is dropped when the uppercased name contains
    any secret substring (``KEY``, ``TOKEN``, ``SECRET``, ``PASSWORD``,
    ``AUTH``, ...).  Everything else is kept.  The match is name-only: a value
    such as ``DATABASE_URL`` (no secret substring in the name) is kept.

    The input dict is never mutated and ``None`` is never returned.  Because a
    *merged* env dict cannot remove variables (keys absent from the merge dict
    stay in the base), scrubbing must run on the base copy *before* any
    caller-provided overrides are merged in.
    """
    # Security-critical: do not delegate to a native/older allowlist that checks
    # safe prefixes before secret substrings (KIMIX_API_KEY, GIT_TOKEN, ...).
    scrubbed: dict[str, str] = {}
    for name, value in env.items():
        upper = name.upper()
        if _is_safe_env_name(upper):
            scrubbed[name] = value
            continue
        if any(part in upper for part in _ENV_SECRET_PARTS):
            continue
        if upper.startswith("PIP_") and "://" in value and "@" in value:
            # Index URLs with embedded credentials are secrets too.
            continue
        scrubbed[name] = value
    return scrubbed


_SAFE_ENV_EXACT = frozenset({
    "PATH",
    "HOME",
    "USER",
    "VIRTUAL_ENV",
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "SSH_CONNECTION",
    "SSH_CLIENT",
    "SSH_TTY",
})

_SAFE_ENV_PREFIXES = (
    "LANG",
    "LC_",
    "TERM",
    "TMP",
    "TEMP",
    "SHELL",
    "LOGNAME",
    "XDG_",
    "PYTHON",
    "CONDA",
    "PROCESSOR_",
    "PROGRAMFILES",
    "APPDATA",
    "LOCALAPPDATA",
    "HOMEDRIVE",
    "HOMEPATH",
    "SYSTEM",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "NUMBER_OF_PROCESSORS",
    "OS",
    "COMPUTERNAME",
    "USERPROFILE",
    "TZ",
    "PWD",
    "SHLVL",
    "GIT_AUTHOR_",
    "GIT_COMMITTER_",
)

_ENV_SECRET_PARTS = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
    "DSN",
    "WEBHOOK",
    "CREDS",
    "BEARER",
    "APIKEY",
)


def _is_safe_env_name(upper: str) -> bool:
    return upper in _SAFE_ENV_EXACT or upper.startswith(_SAFE_ENV_PREFIXES)


def redact_sensitive_output(output: str) -> str:
    """Mask credentials in *output* with ``[REDACTED]``.

    Covers JWTs, PEM private keys, GitHub/GitLab/AWS tokens, auth headers,
    URL userinfo, ``password=``-style assignments and bare bearer tokens.
    Plain text (and short values like ``password=x``) is left untouched.
    """
    if not output:
        return output
    if _native_use_native("TOOLS") and _NATIVE_TOOLS is not None and output.isascii():
        return _NATIVE_TOOLS.redact_sensitive_output(output)
    return _compat_tools()._compat_redact_sensitive_output(output)


def validate_workdir(workdir: str | None) -> str | None:
    """Return ``None`` when *workdir* is safe to use as a working directory.

    Rejects control characters and shell metacharacters (``$ ; | & > < ` ( )
    " ' * ? ! { }``).  ``None``/empty input is always safe.  On rejection
    returns an error message naming the first offending character.
    """
    # Pure-Python delegation (the original had no native fast path): the
    # algorithm lives once in the shim's _compat_validate_workdir.
    return _compat_tools()._compat_validate_workdir(workdir)
