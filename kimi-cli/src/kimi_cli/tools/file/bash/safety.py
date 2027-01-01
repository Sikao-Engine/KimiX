"""Command-side safety helpers for the shell tool family (Bash / Powershell / Run).

Pure functions only: no tool imports (import-cycle safe).  Uses only the
standard library plus ``regex`` (imported as ``re``).

The hardline floor blocks commands that are unconditionally destructive —
recursive deletes of root/home, device formatting, ``dd`` to raw devices,
system power commands, fork bombs, ``kill`` of PID 1, and Windows
``format``/``del`` of a drive root — even when spelling tricks (quoting,
backslash escapes, case) are used to obfuscate them.

The self-kill guard (:func:`self_kill_hint`) stops the LLM backend from
accidentally terminating the very process hosting the agent: kill-style
commands (``kill``/``tskill``/``taskkill``/``Stop-Process``/``pkill``/
``killall``/``wmic ... delete``) whose target PID is the agent process or
one of its ancestors, or whose image-name/pattern target matches the
agent's own image name or command line.  PID targets reached through a
shell loop variable — ``for pid in 4100 5000; do taskkill /PID $pid; done``
(bash) and ``foreach ($pid in 4100,5000) { Stop-Process -Id $pid }``
(PowerShell) — are resolved against the loop's literal PID list, so a
batch kill that includes the agent's own PID is still blocked.
"""

import os
import sys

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

__all__ = [
    "check_hardline_blocked",
    "check_read_only_command",
    "command_detection_variants",
    "detect_hardline_command",
    "detect_self_kill",
    "foreground_background_guidance",
    "neutralize_tool_text",
    "read_only_command_violation",
    "safe_block_description",
    "self_kill_hint",
    "validate_workdir",
]


def command_detection_variants(command: str) -> list[str]:
    """Produce deobfuscation variants of *command* used to defeat quoting tricks.

    Returns a deduped list (at most 3 entries):

    1. the whitespace-collapsed original,
    2. a deobfuscated variant with quote chars and backslash escapes removed
       (``r\\m -rf /`` -> ``rm -rf /``) and lowercased,
    3. the fully lowercase collapsed original.

    ``detect_hardline_command`` is run over every variant so that any single
    variant spelling that matches a hardline pattern is caught.
    """
    return _compat_tools()._compat_command_detection_variants(command)


def _segment_tokens(text: str, start: int) -> list[str]:
    """Collect whitespace-separated tokens after *start* within one shell segment.

    The scan stops at shell separators (``;``, ``&&``, ``||``, ``|``, newline)
    so that a later segment's tokens cannot satisfy an earlier command's rule.
    """
    return _compat_tools()._compat_segment_tokens(text, start)


def _looks_like_flag(token: str) -> bool:
    """Return True when *token* is an option flag (``-rf``, ``--recursive``,
    or Windows ``/s``-style switches).  A bare ``/`` (the root path) is not."""
    return _compat_tools()._compat_looks_like_flag(token)


def detect_hardline_command(command: str) -> tuple[bool, str | None]:
    """Return ``(True, description)`` when *command* matches a hardline pattern.

    The check is case-insensitive and tolerant of extra whitespace; callers
    should additionally run :func:`command_detection_variants` (see
    :func:`check_hardline_blocked`) to defeat quote/escape obfuscation.
    """
    return _compat_tools()._compat_detect_hardline_command(command)


def check_hardline_blocked(command: str) -> tuple[bool, str | None]:
    """Single entry point: run the hardline detector over all deobfuscation
    variants of *command*.

    Returns ``(True, "<human description>")`` when any variant matches, else
    ``(False, None)``.
    """
    if _native_use_native("TOOLS") and _NATIVE_TOOLS is not None and command.isascii():
        return _NATIVE_TOOLS.check_hardline_blocked(command)
    return _compat_tools()._compat_check_hardline_blocked(command)


_SENSITIVE_BLOCK_DESCRIPTION_REWRITES = (
    ("Fork bomb pattern detected", "Process-spawning loop pattern detected"),
    (
        "`kill` targeting PID 1 (or `$PPID`) is blocked",
        "PID-1 signal targeting (or `$PPID`) is blocked",
    ),
)

_PROCESS_WORDING_REWRITES = (
    ("the process was killed by ", "the process was stopped by "),
    ("the shell was killed rather than ", "the shell was stopped rather than "),
    ("killed by signal ", "stopped by signal "),
    ("terminated by ", "stopped by "),
)


def neutralize_tool_text(text: str | None) -> str | None:
    """Return *text* with process-termination wording made neutral.

    Shell-tool exit-code explanations (native or pure-Python) can say a
    process was "killed" or "terminated".  Those words can trip provider
    content filters, so tool-facing messages use neutral wording instead.
    """
    if text is None:
        return None
    for old, new in _PROCESS_WORDING_REWRITES:
        text = text.replace(old, new)
    return text


def safe_block_description(desc: str | None) -> str:
    """Rewrite hardline block descriptions into neutral safety wording.

    The detector (native or pure-Python fallback) returns detailed
    descriptions that may contain provider-sensitive words.  The model only
    needs to know the command was refused and why in neutral terms, so this
    helper normalizes the known descriptions before they enter the
    conversation as a tool error.
    """
    text = desc or "Unsafe command blocked"
    for old, new in _SENSITIVE_BLOCK_DESCRIPTION_REWRITES:
        text = text.replace(old, new)
    return text

    # ``validate_workdir`` moved to :mod:`kimi_cli.tools.security`; re-exported
    # here for compatibility with existing shell-tool callers.
from kimi_cli.tools.security import validate_workdir as validate_workdir  # noqa: F401, E402


def foreground_background_guidance(command: str) -> str | None:
    """Return a short hint when *command* looks long-lived (dev servers,
    watchers, ``docker compose up``, trailing ``&``, ``nohup``/``setsid``).

    Quoted content is ignored so keywords inside strings don't match.
    Returns ``None`` for ordinary commands.
    """
    if not command or not command.strip():
        return None
    if _native_use_native("TOOLS") and _NATIVE_TOOLS is not None and command.isascii():
        return _NATIVE_TOOLS.foreground_background_guidance(command)
    return _compat_tools()._compat_foreground_background_guidance(command)


# ── Self-kill guard ──────────────────────────────────────────────────────────
#
# The LLM backend occasionally resolves the wrong PID (or reaches for a broad
# image-name/pattern kill such as ``taskkill /IM python.exe /F`` or
# ``pkill -f python``) and would terminate the very process hosting the
# agent.  ``self_kill_hint`` compares kill targets against the current PID,
# its ancestors, and the agent's own image name / command line, returning a
# smart hint so the tool can refuse to execute such a command.

_AGENT_PIDS_CACHE: set[int] | None = None
_AGENT_IMAGE_NAMES_CACHE: set[str] | None = None
_AGENT_CMDLINE_CACHE: str | None = None

# Words that make a following ``kill`` act on container/remote entities rather
# than host PIDs (``docker kill <container>``, ``kubectl kill`` ...).
_KILL_PRECEDING_SKIP = frozenset({"docker", "podman", "kubectl", "compose"})

# Executable-style suffixes stripped when deriving image-name stems.
_EXECUTABLE_SUFFIXES = ("exe", "com", "bat", "cmd", "py", "sh")


def _posix_ppid(pid: int) -> int | None:
    """Return the parent PID of *pid* via ``/proc`` (None when unavailable)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii", errors="replace") as fh:
            stat = fh.read()
        # ``comm`` (field 2) is parenthesized and may contain spaces/parens;
        # the ppid is the second whitespace-separated field after the last ``)``.
        tail = stat.rsplit(")", 1)[1].split()
        return int(tail[1])
    except (OSError, ValueError, IndexError):
        return None


def _windows_parent_map() -> dict[int, int]:
    """Return a ``pid -> parent pid`` map via a Toolhelp32 snapshot.

    Returns an empty dict on any failure so the caller degrades to just
    ``getpid()``/``getppid()``.
    """
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),  # ULONG_PTR
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = ctypes.c_void_p
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.Process32FirstW.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    snapshot = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    if not snapshot or snapshot == ctypes.c_void_p(-1).value:
        return {}
    result: dict[int, int] = {}
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        ok = kernel32.Process32FirstW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
        while ok:
            result[int(entry.th32ProcessID)] = int(entry.th32ParentProcessID)
            ok = kernel32.Process32NextW(ctypes.c_void_p(snapshot), ctypes.byref(entry))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(snapshot))
    return result


def _agent_pids() -> set[int]:
    """Return the current PID plus all ancestor PIDs (cached for process life).

    Killing any of these terminates the agent session.  The ancestor walk
    never fails hard: worst case it degenerates to ``{getpid(), getppid()}``.
    """
    global _AGENT_PIDS_CACHE
    if _AGENT_PIDS_CACHE is not None:
        return _AGENT_PIDS_CACHE
    pids = {os.getpid()}
    ppid = os.getppid()
    if ppid > 0:
        pids.add(ppid)
    current = ppid
    if os.name == "nt":
        try:
            parent_map = _windows_parent_map()
        except Exception:
            parent_map = {}
        for _ in range(64):
            parent = parent_map.get(current, 0)
            if parent <= 0 or parent in pids:
                break
            pids.add(parent)
            current = parent
    else:
        for _ in range(64):
            parent = _posix_ppid(current)
            if parent is None or parent <= 1 or parent in pids:
                break
            pids.add(parent)
            current = parent
    _AGENT_PIDS_CACHE = pids
    return pids


def _split_image_name(name: str) -> tuple[str, str]:
    """Return ``(basename, stem)`` of *name*, lowercased.

    The stem drops a known executable suffix (``python.exe`` -> ``python``);
    other dotted names (``python3.12``) keep their full form as the stem.
    """
    base = re.split(r"[\\/]", name.strip().strip("\"'"))[-1].lower()
    stem, dot, ext = base.rpartition(".")
    if dot and stem and ext in _EXECUTABLE_SUFFIXES:
        return base, stem
    return base, base


def _agent_image_names() -> set[str]:
    """Return lowercase image names identifying the agent process (cached).

    Covers the interpreter/launcher basename (``python.exe``) and its stem
    (``python``) for both ``sys.executable`` and ``sys.argv[0]`` (e.g. the
    ``kimi`` console script), so name-based kills of the agent are caught.
    """
    global _AGENT_IMAGE_NAMES_CACHE
    if _AGENT_IMAGE_NAMES_CACHE is not None:
        return _AGENT_IMAGE_NAMES_CACHE
    candidates = [sys.executable]
    if sys.argv and sys.argv[0]:
        candidates.append(sys.argv[0])
    names: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        base, stem = _split_image_name(candidate)
        # Names shorter than 3 chars (e.g. a ``5.py`` scratch-script stem)
        # are too generic to match safely.
        if len(base) >= 3:
            names.add(base)
        if len(stem) >= 3:
            names.add(stem)
    _AGENT_IMAGE_NAMES_CACHE = names
    return names


def _agent_cmdline() -> str:
    """Return the agent's own command line (cached); used for ``pkill -f``."""
    global _AGENT_CMDLINE_CACHE
    if _AGENT_CMDLINE_CACHE is None:
        argv = list(sys.argv) if sys.argv else []
        _AGENT_CMDLINE_CACHE = " ".join([sys.executable, *argv])
    return _AGENT_CMDLINE_CACHE


def _segment_text(text: str, start: int) -> str:
    """Return the shell segment (up to ``;``/``&&``/``||``/``|``/newline) at *start*."""
    return re.split(r";|\|\||&&|\||\n", text[start:], maxsplit=1)[0]


def _numeric_pid_targets(tokens: list[str]) -> list[int]:
    """Return integer PIDs among *tokens* (flags excluded; comma lists split)."""
    pids: list[int] = []
    for token in tokens:
        if _looks_like_flag(token):
            continue
        for part in token.split(","):
            part = part.strip().strip("\"'()")
            if part.isdigit():
                pids.append(int(part))
                continue
            # PowerShell expression style: ``2100).Kill()`` from e.g.
            # ``(Get-Process -Id 2100).Kill()`` — leading digits followed by
            # ``)`` or ``.`` still denote a PID.
            expr = re.match(r"^(\d+)[).]", part)
            if expr:
                pids.append(int(expr.group(1)))
    return pids


# Loop-headers that bind a variable to a literal PID list.  The bash form is
# ``for pid in 4100 5000; do ...``, the PowerShell form is
# ``foreach ($pid in 4100,5000) { ... }``.  Only *literal* numeric list
# entries can be resolved statically; unresolvable sources (command
# substitution, globs, other variables) never feed the guard so unknown
# data is never assumed to be the agent.
_LOOP_PID_HEADERS = (
    # bash/POSIX: ``for pid in 4100 5000; do`` (list ends at the first ``;``)
    r"\bfor\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\s+([^;]+)",
    # PowerShell: ``foreach ($pid in 4100,5000) {`` (list ends at ``)``)
    r"\bforeach\s*\(\s*\$([A-Za-z_][A-Za-z0-9_]*)\s+in\s+([^)]+)\)",
)


# Characters that mark a loop source as not statically resolvable
# (``$(pgrep ...)``, ``${list}``, globs, backticks, tilde expansion).
_UNRESOLVABLE_LOOP_SOURCE_CHARS = frozenset("$*?[`~")


def _loop_pid_sources(text: str) -> dict[str, list[int]]:
    """Map loop-variable names (lowercased) to their literal numeric PID lists.

    Detects bash ``for pid in 4100 5000; do ...`` and PowerShell
    ``foreach ($pid in 4100,5000) { ... }`` headers.  Comma-separated and
    space-separated lists are both accepted.  Entries that are not plain
    integers (substitutions, globs, word lists) are skipped, so the returned
    map only contains PIDs the command provably iterates over.
    """
    sources: dict[str, list[int]] = {}
    for pattern in _LOOP_PID_HEADERS:
        for match in re.finditer(pattern, text):
            var = match.group(1).lower()
            pids = sources.setdefault(var, [])
            for token in match.group(2).split():
                if _UNRESOLVABLE_LOOP_SOURCE_CHARS.intersection(token):
                    continue
                for part in token.split(","):
                    part = part.strip().strip("\"'")
                    if part.isdigit():
                        pid = int(part)
                        if pid not in pids:
                            pids.append(pid)
    return sources


def _variable_pid_hit(
    tokens: list[str],
    loop_sources: dict[str, list[int]],
    protected_pids: set[int],
    via: str,
) -> str | None:
    """Return a description when *tokens* pass a protected PID via a loop var.

    Kill targets written as ``$pid`` / ``${pid}`` (optionally quoted) inside
    e.g. ``for pid in 4100 5000; do taskkill /PID $pid; done`` are resolved
    through *loop_sources* (see :func:`_loop_pid_sources`); when any bound
    PID is protected the kill is described.  Returns ``None`` when no token
    names a loop variable bound to a protected PID.
    """
    for token in tokens:
        stripped = token.strip().strip("\"'")
        match = re.fullmatch(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", stripped)
        if not match:
            continue
        pids = loop_sources.get(match.group(1).lower())
        if not pids:
            continue
        pid_list = ", ".join(str(pid) for pid in pids)
        for pid in pids:
            if pid in protected_pids:
                return (
                    f"targets PID {pid} via {via} through loop variable "
                    f"`${match.group(1)}` (bound to PIDs {pid_list}), which "
                    "is the agent process or one of its parent processes"
                )
    return None


def _name_kill_hit(token: str, image_names: set[str]) -> str | None:
    """Return the matched agent image name when *token* names the agent process.

    Handles exact names (``python.exe``), suffix-less stems (``python``) and
    PowerShell-style trailing wildcards (``python*``).
    """
    base, stem = _split_image_name(token)
    if not base or not re.search(r"[a-z0-9]", base, re.IGNORECASE):
        return None
    if base.endswith("*"):
        prefix = base[:-1]
        if len(prefix) < 3:
            return None
        for name in image_names:
            if name.startswith(prefix):
                return name
        return None
    for name in image_names:
        if base == name or stem == name:
            return name
    return None


def _pattern_kill_hit(pattern: str, haystacks: list[str]) -> str | None:
    """Return the haystack matched by a pkill-style regex *pattern*.

    pkill treats the pattern as an extended regex (substring search); a
    pattern that fails to compile falls back to a plain substring test.
    Tokens without any alphanumeric character (``()``, ``$@`` from shell
    function definitions/wrappers) are never treated as patterns.
    """
    p = pattern.strip().strip("\"'")
    if not p or not re.search(r"[a-z0-9]", p, re.IGNORECASE):
        return None
    for haystack in haystacks:
        if not haystack:
            continue
        try:
            if re.search(p, haystack, re.IGNORECASE):
                return haystack
        except re.error:
            if p.lower() in haystack.lower():
                return haystack
    return None


def _pkill_full_match(tokens: list[str]) -> bool:
    """Return True when pkill *tokens* include the ``-f``/``--full`` flag."""
    for token in tokens:
        tl = token.lower()
        if tl == "--full":
            return True
        if tl.startswith("-") and not tl.startswith("--") and "f" in tl[1:]:
            return True
    return False


def detect_self_kill(
    command: str,
    *,
    protected_pids: set[int] | None = None,
    image_names: set[str] | None = None,
    cmdline: str | None = None,
) -> str | None:
    """Return a short description when *command* would kill the agent process.

    Detects kill-style commands — POSIX ``kill``, Windows ``tskill`` /
    ``taskkill`` (``/PID``, ``/FI "PID eq n"``, ``/IM``), PowerShell
    ``Stop-Process`` (``-Id``/``-Name``, plus ``Get-Process`` piped into a
    kill), ``pkill``/``killall`` name patterns (``pkill -f`` matches against
    the full agent command line), and ``wmic ... ProcessId=n ... delete`` —
    whose target is one of *protected_pids* or whose name/pattern target
    matches the agent's own image name.  Returns ``None`` for safe commands.

    The keyword arguments exist for testing; the defaults describe the live
    agent process (current PID + ancestors, own image names, own cmdline).
    """
    if not command or not command.strip():
        return None
    if protected_pids is None:
        protected_pids = set(_agent_pids())
    if image_names is None:
        image_names = set(_agent_image_names())
    if cmdline is None:
        cmdline = _agent_cmdline()
    if not protected_pids:
        return None
    image_names = {n.lower() for n in image_names if n}
    text = " ".join(command.split()).lower()
    # PID lists bound to shell loop variables (``for pid in 4100 ...`` /
    # ``foreach ($pid in 4100,...)``) so ``taskkill /PID $pid`` inside a
    # batch loop that includes the agent's PID is still caught.
    loop_sources = _loop_pid_sources(text)

    def _pid_hit(tokens: list[str], via: str) -> str | None:
        for pid in _numeric_pid_targets(tokens):
            if pid in protected_pids:
                return (
                    f"targets PID {pid} via {via}, which is the agent process "
                    "or one of its parent processes"
                )
        return None

    # 1. POSIX kill / Windows tskill: numeric PID targets.
    for match in re.finditer(r"\b(?:kill|tskill)(?:\.exe)?\b", text):
        word = match.group(0)
        if word.startswith("kill"):
            prev = text[: match.start()].rstrip().split()
            if prev and prev[-1] in _KILL_PRECEDING_SKIP:
                continue  # docker/podman/kubectl kill: container, not a host PID
        tokens = _segment_tokens(text, match.end())
        hit = _pid_hit(tokens, "a process-signal command")
        if hit is not None:
            return hit
        hit = _variable_pid_hit(tokens, loop_sources, protected_pids, "a process-signal command")
        if hit is not None:
            return hit

    # 2. taskkill: /PID values and /FI pid filters (numeric scan), /IM names.
    for match in re.finditer(r"\btaskkill(?:\.exe)?\b", text):
        tokens = _segment_text(text, match.end()).split()
        hit = _pid_hit(tokens, "`taskkill`")
        if hit is not None:
            return hit
        hit = _variable_pid_hit(tokens, loop_sources, protected_pids, "`taskkill`")
        if hit is not None:
            return hit
        for index, token in enumerate(tokens[:-1]):
            if token == "/im":
                name_hit = _name_kill_hit(tokens[index + 1], image_names)
                if name_hit is not None:
                    return (
                        f"targets the process image `{name_hit}` via `taskkill /IM`, "
                        "which also matches the agent process"
                    )

    # 3. Stop-Process -Id / -Name, and Get-Process piped into a kill.
    for match in re.finditer(r"\bstop-process\b", text):
        tokens = _segment_tokens(text, match.end())
        hit = _pid_hit(tokens, "`Stop-Process`")
        if hit is not None:
            return hit
        hit = _variable_pid_hit(tokens, loop_sources, protected_pids, "`Stop-Process`")
        if hit is not None:
            return hit
        for token in tokens:
            if _looks_like_flag(token):
                continue
            name_hit = _name_kill_hit(token, image_names)
            if name_hit is not None:
                return (
                    f"targets the process name `{name_hit}` via `Stop-Process`, "
                    "which also matches the agent process"
                )
    if "stop-process" in text or "| kill" in text or ".kill()" in text:
        for match in re.finditer(r"\bget-process\b", text):
            tokens = _segment_tokens(text, match.end())
            hit = _pid_hit(tokens, "`Get-Process` piped to a process stop")
            if hit is not None:
                return hit
            hit = _variable_pid_hit(
                tokens, loop_sources, protected_pids, "`Get-Process` piped to a process stop"
            )
            if hit is not None:
                return hit
            for token in tokens:
                if _looks_like_flag(token):
                    continue
                name_hit = _name_kill_hit(token, image_names)
                if name_hit is not None:
                    return (
                        f"targets the process name `{name_hit}` via `Get-Process` "
                        "piped to a process stop, which also matches the agent process"
                    )

    # 4. pkill / killall: name patterns; ``pkill -f`` matches full cmdlines.
    for match in re.finditer(r"\b(?:pkill|killall)(?:\.exe)?\b", text):
        is_pkill = match.group(0).startswith("pkill")
        segment_tokens = _segment_tokens(text, match.end())
        full = is_pkill and _pkill_full_match(segment_tokens)
        for token in segment_tokens:
            if _looks_like_flag(token):
                continue
            if is_pkill:
                haystacks = sorted(image_names)
                if full and cmdline:
                    haystacks.append(cmdline)
                pattern_hit = _pattern_kill_hit(token, haystacks)
                if pattern_hit is not None:
                    display = token.strip().strip("\"'")
                    return (
                        f"targets processes matching `{display}` via "
                        f"`pkill{' -f' if full else ''}`, which also matches "
                        "the agent process"
                    )
            else:
                name_hit = _name_kill_hit(token, image_names)
                if name_hit is not None:
                    return (
                        f"targets the process name `{name_hit}` via `killall`, "
                        "which also matches the agent process"
                    )

    # 5. wmic process where ProcessId=<pid> delete / call terminate.
    for match in re.finditer(r"\bwmic(?:\.exe)?\b", text):
        segment = _segment_text(text, match.end())
        if not re.search(r"\b(?:delete|terminate)\b", segment):
            continue
        pid_match = re.search(r"processid\s*=\s*(\d+)", segment)
        if pid_match and int(pid_match.group(1)) in protected_pids:
            return (
                f"targets PID {pid_match.group(1)} via `wmic`, which is the "
                "agent process or one of its parent processes"
            )
        var_match = re.search(
            r"processid\s*=\s*\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", segment
        )
        if var_match:
            pids = loop_sources.get(var_match.group(1).lower(), [])
            for pid in pids:
                if pid in protected_pids:
                    pid_list = ", ".join(str(p) for p in pids)
                    return (
                        f"targets PID {pid} via `wmic` through loop variable "
                        f"`${var_match.group(1)}` (bound to PIDs {pid_list}), "
                        "which is the agent process or one of its parent "
                        "processes"
                    )

    return None


_SELF_KILL_GUIDANCE = (
    "If you meant to stop a different process, re-check its PID first "
    "(`tasklist` / `Get-Process` / `ps aux`) and retry with a PID that does "
    "not belong to the agent. If the target merely shares the agent's image "
    "name, stop that specific PID instead of a name/pattern match. If "
    "you really intend to stop or restart the agent itself, ask the user to "
    "do it from outside this session."
)


def self_kill_hint(command: str) -> str | None:
    """Return a smart hint when *command* would kill the running agent process.

    Runs :func:`detect_self_kill` over every deobfuscation variant (see
    :func:`command_detection_variants`) so quoting/backslash/case tricks are
    caught.  The returned message explains what was detected, which PID is
    the agent, and safer alternatives; ``None`` means the command is safe.
    """
    if not command or not command.strip():
        return None
    protected = set(_agent_pids())
    names = set(_agent_image_names())
    cmdline = _agent_cmdline()
    for variant in command_detection_variants(command):
        desc = detect_self_kill(
            variant, protected_pids=protected, image_names=names, cmdline=cmdline
        )
        if desc is not None:
            return (
                f"The command {desc}. Executing it would end this agent "
                f"session (current agent PID: {os.getpid()}). "
                + _SELF_KILL_GUIDANCE
            )
    return None


# ── Read-only command guard (explore subagents / read-only runtimes) ────────
#
# Explore subagents load the real bash/pwsh tools so read-only inspection
# (git status/log/diff/show, ls, find, wc, head, tail, rg, python -c ...) works,
# but they must never mutate the workspace.  The guard is a strict allowlist:
# every pipeline/sequence segment must invoke a known read-only command with
# safe arguments; anything unknown or risky (file redirection, command
# substitution, backgrounding, subshell grouping, write flags, ...) is
# rejected with an explanation.

_RO_BASH_COMMANDS = frozenset({
    "ls", "dir", "pwd", "tree", "stat", "file", "du", "df", "which", "where",
    "whereis", "type", "realpath", "readlink", "basename", "dirname", "find",
    "wc", "head", "tail", "cat", "less", "more", "nl", "tac", "rev", "cut",
    "sort", "uniq", "tr", "column", "paste", "comm", "diff", "cmp", "md5sum",
    "sha1sum", "sha256sum", "cksum", "od", "hexdump", "strings", "jq", "rg",
    "grep", "egrep", "fgrep", "echo", "printf", "cd", "test", "git", "python",
    "python3", "py",
})

_RO_PWSH_COMMANDS = frozenset({
    "get-childitem", "dir", "ls", "gci", "get-content", "cat", "gc", "type",
    "get-item", "gi", "get-location", "pwd", "gl", "get-process", "gps", "ps",
    "get-command", "gcm", "get-help", "help", "man", "get-filehash", "get-date",
    "get-member", "gm", "measure-object", "measure", "select-object", "select",
    "select-string", "sls", "sort-object", "sort", "where-object", "where", "?",
    "format-table", "ft", "format-list", "fl", "out-string", "write-output",
    "echo", "write", "write-host", "convertto-json", "convertfrom-json",
    "test-path", "resolve-path", "join-path", "split-path", "compare-object",
    "diff", "compare", "get-unique", "gu", "group-object", "group",
    "get-history", "history", "get-variable", "gv", "get-module", "cd",
    "set-location", "sl", "git", "python", "python3", "py",
    "rg", "findstr",
})

_RO_FORBIDDEN_PYTHON_RE = re.compile(
    r"(?i)(\bopen\s*\(|\bexec\s*\(|\beval\s*\(|\bcompile\s*\(|__import__|"
    r"\bwrite\b|\bwritelines\b|\bunlink\b|\bremove\b|\brmdir\b|\brmtree\b|"
    r"\brename\b|\breplace\b|\bmkdir\b|\bmakedirs\b|\bchmod\b|\bchown\b|"
    r"\bsystem\b|\bpopen\b|\bsubprocess\b|\bshutil\b|\bos\.|\bsocket\b|"
    r"\btruncate\b|\btouch\b|\bchdir\b|\bsymlink\b|\bhardlink\b)"
)

_RO_DANGEROUS_ARG_PREFIXES: dict[str, tuple[str, ...]] = {
    "find": ("-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fls"),
    "sort": ("-o", "--output"),
    "tree": ("-o",),
    "rg": ("--pre",),
    "grep": ("--pre",),
    "egrep": ("--pre",),
    "fgrep": ("--pre",),
}

_RO_GIT_READ_SUBCOMMANDS = frozenset({
    "status", "log", "diff", "show", "blame", "grep", "ls-files", "ls-tree",
    "ls-remote", "rev-parse", "rev-list", "describe", "shortlog", "reflog",
    "cat-file", "name-rev", "merge-base", "whatchanged", "show-ref",
    "for-each-ref", "symbolic-ref", "check-ignore", "check-attr",
    "count-objects", "diff-tree", "diff-files", "diff-index", "range-diff",
    "show-branch", "help", "version", "verify-commit", "verify-tag", "cherry",
    "branch", "remote", "tag", "config", "stash", "worktree", "submodule",
})
_RO_GIT_GLOBAL_VALUE_OPTS = frozenset({
    "-C", "-c", "--git-dir", "--work-tree", "--namespace", "--config-env",
    "--super-prefix",
})
_RO_GIT_BRANCH_MUTATION_FLAGS = frozenset({
    "-d", "-D", "-m", "-M", "-c", "-C", "--delete", "--move", "--copy",
    "--create", "--rename", "--edit-description", "-u", "--set-upstream",
    "--unset-upstream",
})
_RO_GIT_BRANCH_READ_FLAGS = frozenset({
    "-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose", "--list", "-l",
    "--show-current", "--contains", "--merged", "--no-merged", "--no-contains",
    "--points-at", "--sort", "--format", "--column", "--color", "--no-color",
    "--omit-empty", "--abbrev", "--no-abbrev",
})
_RO_GIT_TAG_READ_FLAGS = frozenset({
    "-l", "--list", "-n", "--contains", "--no-contains", "--merged",
    "--no-merged", "--points-at", "--sort", "--format", "--verify", "-v",
    "--column", "--color", "--no-color", "--omit-empty",
})
_RO_GIT_CONFIG_READ_FLAGS = frozenset({
    "--get", "--get-all", "--get-regexp", "--get-urlmatch", "--get-color",
    "--get-colorbool", "-l", "--list", "--show-origin", "--show-scope",
    "--name-only", "--includes", "--no-includes",
})


def _ro_flag_matches(arg: str, flags: frozenset[str] | tuple[str, ...]) -> bool:
    if arg in flags:
        return True
    base = arg.split("=", 1)[0]
    return base in flags


def _ro_git_subcommand_violation(sub: str, rest: list[str]) -> str | None:
    if sub == "branch":
        for tok in rest:
            if tok in _RO_GIT_BRANCH_MUTATION_FLAGS or tok.startswith(
                ("--set-upstream-to", "--unset-upstream")
            ):
                return f"`git branch {tok}` would modify a branch"
        positional = [tok for tok in rest if not tok.startswith("-")]
        has_read_flag = any(
            _ro_flag_matches(tok, _RO_GIT_BRANCH_READ_FLAGS) for tok in rest
        )
        if positional and not has_read_flag:
            return "`git branch <name>` would create a branch; use a read-only branch listing"
        return None
    if sub == "remote":
        if not rest:
            return None
        first = rest[0]
        if first in ("-v", "--verbose", "show", "get-url"):
            return None
        return f"`git remote {first}` is not a read-only operation"
    if sub == "tag":
        if not rest:
            return None
        if any(_ro_flag_matches(tok, _RO_GIT_TAG_READ_FLAGS) for tok in rest):
            return None
        return "`git tag` without a read-only listing flag could create a tag"
    if sub == "config":
        positional = [tok for tok in rest if not tok.startswith("-")]
        if any(_ro_flag_matches(tok, _RO_GIT_CONFIG_READ_FLAGS) for tok in rest):
            return None
        if len(positional) <= 1:
            return None
        return "`git config` with a value argument would write configuration"
    if sub == "stash":
        if rest and rest[0] in ("list", "show"):
            return None
        return "only `git stash list` / `git stash show` are read-only"
    if sub == "worktree":
        if not rest or rest[0] == "list":
            return None
        return f"`git worktree {rest[0]}` would modify worktrees"
    if sub == "submodule":
        if rest and rest[0] in ("status", "summary"):
            return None
        return "only `git submodule status` / `summary` are read-only"
    if sub == "reflog":
        if rest and rest[0] in ("expire", "delete", "remove"):
            return f"`git reflog {rest[0]}` would modify the reflog"
        return None
    if sub == "symbolic-ref":
        positional = [tok for tok in rest if not tok.startswith("-")]
        if len(positional) > 1:
            return "`git symbolic-ref` with a new target would modify HEAD"
        return None
    if sub in ("diff", "log", "show"):
        for tok in rest:
            if tok == "--output" or tok.startswith("--output="):
                return "`--output` writes a file and is not allowed in read-only mode"
        return None
    return None


def _ro_git_violation(args: list[str]) -> str | None:
    i = 0
    n = len(args)
    while i < n:
        tok = args[i]
        if tok.startswith("-"):
            if tok in _RO_GIT_GLOBAL_VALUE_OPTS:
                i += 2
                continue
            if tok.startswith(
                ("--git-dir=", "--work-tree=", "--namespace=", "--config-env=")
            ):
                i += 1
                continue
            i += 1
            continue
        break
    if i >= n:
        return None  # bare `git` / `git --version`
    sub = args[i].lower()
    rest = args[i + 1 :]
    if sub not in _RO_GIT_READ_SUBCOMMANDS:
        return f"`git {sub}` is not a read-only git command"
    return _ro_git_subcommand_violation(sub, rest)


def _ro_python_violation(args: list[str]) -> str | None:
    if not args:
        return "`python` without arguments is not allowed in read-only mode"
    if len(args) == 1 and args[0] in ("--version", "-V"):
        return None
    if len(args) >= 2 and args[0] == "-c":
        code = args[1]
        if _RO_FORBIDDEN_PYTHON_RE.search(code):
            return "`python -c` code contains file-writing or process-spawning operations"
        return None
    return (
        "only `python -c <read-only code>` or `python --version` is allowed "
        "in read-only mode"
    )


def _ro_has_command_substitution(command: str, shell: str = "bash") -> bool:
    """Detect command substitution; PowerShell backtick is an escape char, not `$()`."""
    is_pwsh = shell == "pwsh"
    quote: str | None = None
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if quote == "'":
            if ch == "'":
                if is_pwsh and i + 1 < n and command[i + 1] == "'":
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if quote == '"':
            if is_pwsh:
                # In PowerShell double quotes, backtick escapes the next char
                # (`"`, `` `n ``, `` `$ `` ...) so `` `$(...) `` is literal too.
                if ch == "`" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    quote = None
                    i += 1
                    continue
                if ch == "$" and i + 1 < n and command[i + 1] == "(":
                    return True
                i += 1
                continue
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "`" or (ch == "$" and i + 1 < n and command[i + 1] == "("):
                return True
            i += 1
            continue
        if is_pwsh:
            if ch in ("'", '"'):
                quote = ch
                i += 1
                continue
            if ch == "`" and i + 1 < n:
                # PowerShell escape sequence (`` `n ``, `` `t ``, line continuation):
                # skip the escaped character, never a command substitution.
                i += 2
                continue
            if ch == "$" and i + 1 < n and command[i + 1] == "(":
                return True
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "`":
            return True
        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            return True
        if ch in ("<", ">") and i + 1 < n and command[i + 1] == "(":
            return True
        i += 1
    return False


def _ro_redirection_violation(command: str) -> str | None:
    quote: str | None = None
    i = 0
    n = len(command)
    while i < n:
        ch = command[i]
        if quote:
            if quote == "'" and ch == "'":
                quote = None
            elif quote == '"' and ch == '"':
                quote = None
            elif ch == "\\" and quote == '"' and i + 1 < n:
                i += 2
                continue
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "<":
            return "input redirection/heredocs ('<') are not allowed in read-only mode"
        if ch == ">":
            j = i + 1
            while j < n and command[j] == ">":
                j += 1
            # fd duplication: >&1, 2>&1, >&-
            if j < n and command[j] == "&":
                k = j + 1
                if k < n and (command[k].isdigit() or command[k] == "-"):
                    while k < n and (command[k].isdigit() or command[k] == "-"):
                        k += 1
                    i = k
                    continue
                return "file redirection is not allowed in read-only mode"
            while j < n and command[j] in " \t":
                j += 1
            start = j
            while j < n and command[j] not in " \t\r\n;|&<>)":
                j += 1
            target = command[start:j].strip("\"'")
            if target not in ("/dev/null", "$null"):
                shown = target or "(missing target)"
                return (
                    f"redirection to '{shown}' is not allowed in read-only mode "
                    "(only /dev/null or $null may be used to discard output)"
                )
            i = j
            continue
        i += 1
    return None


def _ro_split_segments(command: str) -> tuple[list[list[str]], str | None]:
    segments: list[list[str]] = []
    current: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    n = len(command)

    def flush_word() -> None:
        if buf:
            current.append("".join(buf))
            buf.clear()

    def flush_segment() -> None:
        flush_word()
        if current:
            segments.append(list(current))
            current.clear()

    while i < n:
        ch = command[i]
        if quote:
            if quote == "'":
                if ch == "'":
                    quote = None
                else:
                    buf.append(ch)
                i += 1
                continue
            # double quote
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch == "\\" and i + 1 < n and command[i + 1] in '"\\$`\n':
                buf.append(command[i + 1])
                i += 2
                continue
            buf.append(ch)
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(command[i + 1])
            i += 2
            continue
        if ch in " \t\r":
            flush_word()
            i += 1
            continue
        if ch == "\n":
            flush_segment()
            i += 1
            continue
        if ch == ">":
            if not buf and current and current[-1].isdigit():
                current.pop()  # fd prefix, e.g. 2>/dev/null
            flush_word()
            j = i + 1
            while j < n and command[j] == ">":
                j += 1
            if j < n and command[j] == "&":
                j += 1
                while j < n and (command[j].isdigit() or command[j] == "-"):
                    j += 1
                i = j
                continue
            while j < n and command[j] in " \t":
                j += 1
            while j < n and command[j] not in " \t\r\n;|&<>)":
                j += 1
            i = j
            continue
        if ch == "<":
            flush_word()
            j = i + 1
            while j < n and command[j] not in " \t\r\n;|&<>)":
                j += 1
            i = j
            continue
        if ch == ";":
            flush_segment()
            i += 1
            continue
        if ch == "|":
            flush_segment()
            i += 2 if i + 1 < n and command[i + 1] == "|" else 1
            continue
        if ch == "&":
            if i + 1 < n and command[i + 1] == "&":
                flush_segment()
                i += 2
                continue
            return [], "background operator '&' is not allowed in read-only mode"
        if ch in "()":
            return [], f"subshell/grouping syntax '{ch}' is not allowed in read-only mode"
        buf.append(ch)
        i += 1
    if quote:
        return [], "unterminated quote in command"
    flush_segment()
    return segments, None


def _ro_normalize_command(token: str) -> str:
    name = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _ro_segment_violation(tokens: list[str], shell: str) -> str | None:
    tokens = list(tokens)
    if shell == "bash":
        while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
            tokens.pop(0)
    if not tokens:
        return None
    if _ro_normalize_command(tokens[0]) == "rtk":
        tokens = tokens[1:]
        if shell == "bash":
            while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
                tokens.pop(0)
        if not tokens:
            return None
    cmd = _ro_normalize_command(tokens[0])
    args = tokens[1:]
    allowed = _RO_BASH_COMMANDS if shell == "bash" else _RO_PWSH_COMMANDS
    if cmd not in allowed:
        return f"`{tokens[0]}` is not an allowed read-only command in {shell} mode"
    if shell == "pwsh" and any(
        tok in ("{", "}") or tok.startswith("{") or tok.startswith("}")
        for tok in args
    ):
        return "PowerShell script blocks (`{ ... }`) are not allowed in read-only mode"
    if cmd == "git":
        return _ro_git_violation(args)
    if cmd in ("python", "python3", "py"):
        return _ro_python_violation(args)
    for flag in _RO_DANGEROUS_ARG_PREFIXES.get(cmd, ()):
        for arg in args:
            if arg == flag or arg.startswith(flag + "=") or (
                flag.startswith("--") and arg.startswith(flag)
            ):
                return f"`{cmd} {flag}` is not allowed in read-only mode"
    if cmd == "sort":
        for arg in args:
            if arg == "-o" or arg.startswith("-o") or arg.startswith("--output"):
                return "`sort -o` writes a file and is not allowed in read-only mode"
    if cmd == "uniq":
        positional = [a for a in args if not a.startswith("-")]
        if len(positional) > 1:
            return "`uniq` with an output file argument is not allowed in read-only mode"
    if cmd == "xxd":
        return "`xxd` is not allowed in read-only mode"
    return None


def read_only_command_violation(command: str, *, shell: str) -> str | None:
    """Return why *command* is not read-only, or ``None`` when allowed.

    Strict allowlist guard for read-only contexts (``runtime.read_only`` or
    the ``explore`` subagent): every segment of the command must invoke a
    known read-only command with safe arguments; shell redirections to real
    files, command substitution, backgrounding, subshells, and script blocks
    are rejected.
    """
    if not command or not command.strip():
        return None
    if shell not in ("bash", "pwsh"):
        return f"unsupported shell for read-only guard: {shell}"
    if _ro_has_command_substitution(command, shell=shell):
        return "command substitution (`$(...)` / backticks) is not allowed in read-only mode"
    redirect_violation = _ro_redirection_violation(command)
    if redirect_violation is not None:
        return redirect_violation
    segments, split_error = _ro_split_segments(command)
    if split_error is not None:
        return split_error
    for segment in segments:
        violation = _ro_segment_violation(segment, shell)
        if violation is not None:
            return violation
    return None


# Alias with the same naming convention as the hardline check.
check_read_only_command = read_only_command_violation
