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

import regex as re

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

_BARE_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:sk-(?:ant-)?[A-Za-z0-9_-]{12,}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,})(?![A-Za-z0-9_-])"
)

__all__ = [
    "redact_sensitive_output",
    "scrub_child_env",
    "validate_workdir",
]


def scrub_child_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of *env* with credential-looking variables removed.

    Secret substrings are checked before any allowlist; only a small set of
    explicitly non-secret variables (PATH/HOME/VIRTUAL_ENV/SSH_AUTH_SOCK/...)
    are exempt.  Any value carrying URL userinfo credentials is also dropped,
    regardless of the variable name.  The input dict is never mutated and
    ``None`` is never returned.
    """
    scrubbed: dict[str, str] = {}
    for name, value in env.items():
        upper = name.upper()
        if upper in _SAFE_ENV_EXACT or upper.startswith(_SAFE_AUTH_PREFIXES):
            scrubbed[name] = value
            continue
        if any(part in upper for part in _ENV_SECRET_PARTS):
            continue
        if _has_url_credentials(value):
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
_SAFE_AUTH_PREFIXES = ("GIT_AUTHOR_", "GIT_COMMITTER_")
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


def _has_url_credentials(value: str) -> bool:
    """True if any ``scheme://`` occurrence has ``@`` in its authority.

    Covers both ``user:pass@host`` and token-as-username forms such as
    ``https://ghp_token@host`` and checks every URL in the value.
    """
    cursor = 0
    while True:
        marker = value.find("://", cursor)
        if marker < 0:
            return False
        authority = re.split(r"[/?#\s]", value[marker + 3 :], 1)[0]
        if "@" in authority:
            return True
        cursor = marker + 3


def redact_sensitive_output(output: str) -> str:
    """Mask credentials in *output* with ``[REDACTED]``.

    Covers JWTs, PEM private keys, GitHub/GitLab/AWS tokens, auth headers,
    URL userinfo, ``password=``-style assignments and bare bearer tokens.
    Plain text (and short values like ``password=x``) is left untouched.
    """
    if not output:
        return output
    if _native_use_native("TOOLS") and _NATIVE_TOOLS is not None and output.isascii():
        result = _NATIVE_TOOLS.redact_sensitive_output(output)
    else:
        result = _compat_tools()._compat_redact_sensitive_output(output)
    return _BARE_API_KEY_RE.sub("[REDACTED]", result)


def validate_workdir(workdir: str | None) -> str | None:
    """Return ``None`` when *workdir* is safe to use as a working directory.

    Rejects control characters and shell metacharacters (``$ ; | & > < ` ( )
    " ' * ? ! { }``).  ``None``/empty input is always safe.  On rejection
    returns an error message naming the first offending character.
    """
    # Pure-Python delegation (the original had no native fast path): the
    # algorithm lives once in the shim's _compat_validate_workdir.
    return _compat_tools()._compat_validate_workdir(workdir)
