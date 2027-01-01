"""Advisory workspace-change detection for edit-like shell commands.

A scripted edit (``sed -i``, a heredoc Python ``str.replace`` + write, a
redirect, ``cp``/``mv`` ...) can exit 0 while changing nothing — for example a
``str.replace`` pattern whose indentation does not match the file.  The model
then believes the fix landed.  This module gives the Bash tool a cheap,
non-blocking check:

* :func:`is_edit_like_command` — does the command plausibly write files?
  Classifies the shell IR's command contexts: read-only search/inspection
  commands (``grep``/``rg``/``cat``/``head``/``tail``/``find``/``ls`` ...) are
  never writes (their quoted arguments are patterns, not code), shell
  interpreters (``python``/``node``/``bash`` ...) are probed over their full
  text + heredoc bodies (quoted/heredoc code can write), and other commands are
  probed over their quote-free text (``sed -i``, redirects, ``tee``,
  ``cp``/``mv``, write APIs ...).  Falls back to the historical whole-text probe
  when the tolerant shell IR is unavailable.
* :func:`snapshot_workspace` — a pruned, bounded snapshot of the workspace
  (relative path -> ``(size, mtime_ns, xxh64_or_empty)``).  Vendor / cache /
  VCS trees (``.git``, ``node_modules``, ``.venv``, caches, ``dist``/``build``,
  ``__pycache__`` ...) are skipped, small files are content-hashed, and the
  walk aborts (returns ``None``) beyond a file/byte budget so it can never
  dominate a command's cost.  Bounds: at most ``_MAX_FILES`` files, files up to
  ``_MAX_HASHABLE_FILE_BYTES`` are hashed, at most ``_MAX_TOTAL_HASH_BYTES``
  are hashed per snapshot (the rest fall back to a size+mtime comparison).
  Both passes hash independently: the filesystem timestamp granularity is
  coarse enough that a rapid same-size rewrite can keep the same
  ``mtime_ns``, so the content digest is the only reliable same-content
  (no-op) check.  Callers run the snapshots off the event loop.
* :func:`diff_workspace_snapshots` / :func:`workspace_change_note` — report
  the changed relative paths, or the advisory ``<system-warning>`` when an
  edit-like command exited 0 without changing any workspace file.
  :func:`should_skip_noop_warning` suppresses that warning when the command
  legitimately targets pruned directories or absolute paths outside the
  workspace root (the snapshot cannot see those by construction).

Everything here is pure/failure-isolated so a filesystem error can never break
a shell tool call.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Mapping, NamedTuple

import regex as re
import xxhash

__all__ = [
    "EDIT_NOOP_WARNING",
    "diff_workspace_snapshots",
    "is_edit_like_command",
    "should_skip_noop_warning",
    "snapshot_workspace",
    "workspace_change_note",
]

#: Hard bounds so snapshotting stays cheap on large workspaces.  Beyond these
#: the snapshot degrades deliberately: more than ``_MAX_FILES`` files abort the
#: snapshot (returns ``None``, callers skip the advisory); files larger than
#: ``_MAX_HASHABLE_FILE_BYTES`` or after the ``_MAX_TOTAL_HASH_BYTES`` budget
#: are compared by ``(size, mtime_ns)`` instead of content.
_MAX_FILES = 4000
_MAX_HASHABLE_FILE_BYTES = 2 * 1024 * 1024
_MAX_TOTAL_HASH_BYTES = 32 * 1024 * 1024
_MAX_LISTED_PATHS = 8

#: Directories never walked: VCS metadata, dependencies, virtualenvs, caches,
#: build output and agent scratch directories.
_IGNORED_DIR_NAMES = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        ".jj",
        ".sl",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".cache",
        ".tox",
        ".nox",
        ".eggs",
        "dist",
        "build",
        ".next",
        ".nuxt",
        "target",
        ".kimix_cache",
        ".bench-tmp",
        ".idea",
        ".vscode",
        "coverage",
        "htmlcov",
    }
)

_EXTRA_WRITE_PATTERNS = (
    re.compile(r"\bwriteFile(?:Sync)?\s*\("),
    re.compile(r"\bappendFile(?:Sync)?\s*\("),
    re.compile(r"\bcreateWriteStream\s*\("),
    re.compile(r"\bshutil\.(?:copy|copy2|copyfile|copytree|move)\s*\("),
    re.compile(r"\bos\.(?:replace|rename|remove|unlink|makedirs)\s*\("),
)

#: Command heads whose stdout is not a file write: quoted arguments are search
#: patterns / paths, not code, so write indicators inside them (for example
#: ``grep -n "open(p, 'w')" src/a.py``) must not classify the command as an
#: edit.  A truncating redirect on the same command still counts as a write.
_READ_ONLY_HEADS = frozenset(
    {
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "ag",
        "ack",
        "cat",
        "head",
        "tail",
        "ls",
        "stat",
        "wc",
        "diff",
        "colordiff",
        "find",
        "file",
        "du",
        "tree",
    }
)

#: ``find`` flags that make it delete files or run commands (not read-only).
_FIND_WRITE_FLAGS = frozenset(
    {
        "-delete",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
    }
)

#: Shell interpreters / script runners: their quoted arguments and heredoc
#: bodies are code that can write files (``python -c "p.write_text(...)"``,
#: ``python - <<'PY' ... open(..., 'w') ... PY``, ``node -e ...``).
_INTERPRETER_HEADS = frozenset(
    {
        "python",
        "python3",
        "py",
        "node",
        "nodejs",
        "deno",
        "bun",
        "tsx",
        "ts-node",
        "perl",
        "ruby",
        "php",
        "lua",
        "bash",
        "sh",
        "zsh",
        "dash",
        "ksh",
        "pwsh",
        "powershell",
    }
)

#: Executable wrappers whose operand is the real command.
_WRAPPER_HEADS = frozenset(
    {
        "builtin",
        "command",
        "env",
        "exec",
        "nohup",
        "sudo",
        "time",
        "timeout",
        "stdbuf",
        "nice",
        "xargs",
    }
)

EDIT_NOOP_WARNING = (
    "<system-warning>\n"
    "Command exited 0 but no file in the workspace changed. If this command was "
    "meant to edit code, your pattern/indentation may not have matched — verify "
    "the replacement happened (re-read the file / check the diff).\n"
    "</system-warning>"
)

#: Path-component match for a pruned directory name: ``dist/out.js``,
#: ``./build``, ``node_modules/x``, ``cd .kimix_cache`` ...  A bare filename
#: that merely contains the word (``build.rs``) does not match.
_PRUNE_DIR_RE = re.compile(
    r"(?:^|[\s\"'=:(,;/\\])"
    r"(?:" + "|".join(re.escape(name) for name in sorted(_IGNORED_DIR_NAMES)) + r")"
    r"(?=[/\\]|$|[\s\"'),;&|])"
)

#: Absolute-path spellings: Windows drive paths (``C:\x`` / ``C:/x``), UNC
#: shares (``\\server\share``) and POSIX-style absolute paths (``/tmp/x``,
#: Git-Bash ``/d/work/x``).
_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'|&;<>]*"
    r"|\\\\[^\s\"'|&;<>/]+[\\/][^\s\"'|&;<>]*"
    r"|(?<![\w:])/[^\s\"'|&;<>]+"
)


class _CommandView(NamedTuple):
    """One command context extracted from the shell IR."""

    head: str
    text: str
    bodies: tuple[str, ...]
    redirects: bool


def _matches_write(text: str) -> bool:
    """True when *text* carries a shell/source write indicator."""
    if not text or not text.strip():
        return False
    try:
        from kimi_cli.soul.convergence_gate import is_shell_source_write

        if is_shell_source_write("bash", text):
            return True
    except Exception:
        pass
    return any(pattern.search(text) for pattern in _EXTRA_WRITE_PATTERNS)


def _word_value(word: object, source: str) -> str:
    raw = source[word.span.start : word.span.end]
    literal = getattr(word, "literal_value", None)
    return literal if literal is not None else raw


def _effective_command_head(
    word: object, arguments: tuple[object, ...], source: str
) -> tuple[str | None, tuple[object, ...]]:
    """Return ``(head_stem, arguments)`` with simple wrappers unwrapped."""
    try:
        from kimix_native.shell_compat.native_flags import _tool_name
        from kimix_native.shell_compat.nested_shells import _skip_wrapper_prefix
    except Exception:  # pragma: no cover - package half-installed
        return None, arguments
    words: list[object] = [word, *arguments]
    for _ in range(8):
        if not words:
            return None, ()
        head_word = words[0]
        rest = words[1:]
        raw = source[head_word.span.start : head_word.span.end]
        name = _tool_name(raw, getattr(head_word, "literal_value", None))
        if not name:
            return None, tuple(rest)
        if name in _WRAPPER_HEADS and rest:
            try:
                index = _skip_wrapper_prefix(name, rest, source)
            except Exception:
                index = None
            if index is None or index < 0 or index >= len(rest):
                return name, tuple(rest)
            words = list(rest[index:])
            continue
        return name, tuple(rest)
    return None, ()


def _iter_command_nodes(node: object, source: str, depth: int = 0):
    """Yield ``(command_node, source)`` for every command context in *node*."""
    if depth > 16:
        return
    from kimix_native.shell_compat.models import NodeKind

    kind = node.kind
    if kind == NodeKind.SCRIPT:
        for child in getattr(node, "children", ()) or ():
            yield from _iter_command_nodes(child, source, depth + 1)
        for child in getattr(node, "pending_heredocs", ()) or ():
            yield from _iter_command_nodes(child, source, depth + 1)
        return
    if kind == NodeKind.COMMAND:
        yield node, source
        for expansion in getattr(node, "expansions", ()) or ():
            yield from _iter_command_nodes(expansion, source, depth + 1)
        for embedded in getattr(node, "embedded", ()) or ():
            inner = getattr(embedded, "inner", None)
            if inner is not None:
                inner_source = getattr(inner, "source", "") or ""
                if inner_source:
                    yield from _iter_command_nodes(inner, inner_source, depth + 1)
        return
    if kind == NodeKind.EXPANSION:
        child = getattr(node, "child", None)
        if child is not None:
            yield from _iter_command_nodes(
                child, getattr(child, "source", "") or source, depth + 1
            )
        return
    if kind in (NodeKind.COMPOUND, NodeKind.COMMAND_LIST, NodeKind.PIPELINE):
        for attr in ("children", "commands", "parts"):
            for child in getattr(node, attr, ()) or ():
                if isinstance(child, tuple) and len(child) == 2:
                    child = child[1]
                yield from _iter_command_nodes(child, source, depth + 1)
        return


def _collect_command_views(command: str) -> list[_CommandView] | None:
    """Return the shell IR's command contexts, or ``None`` when unavailable."""
    try:
        from kimix_native.shell_compat.models import NodeKind
        from kimix_native.shell_compat.parser import parse

        script = parse(command)
    except Exception:  # pragma: no cover - package half-installed
        return None
    try:
        source = getattr(script, "source", None) or command
        views: list[_CommandView] = []
        for node, node_source in _iter_command_nodes(script, source):
            if node.kind != NodeKind.COMMAND:
                continue
            word = getattr(node, "command_word", None)
            if word is None:
                continue
            head, arguments = _effective_command_head(
                word, tuple(getattr(node, "arguments", ()) or ()), node_source
            )
            if not head:
                continue
            text = node_source[node.span.start : node.span.end]
            bodies: list[str] = []
            for heredoc in getattr(node, "heredocs", ()) or ():
                start = getattr(heredoc, "body_start", None)
                end = getattr(heredoc, "body_end", None)
                if (
                    start is not None
                    and end is not None
                    and 0 <= start < end <= len(node_source)
                ):
                    bodies.append(node_source[start:end])
            redirects = any(
                getattr(redirection, "can_truncate", False)
                for redirection in getattr(node, "redirections", ()) or ()
            )
            if head == "find" and any(
                _word_value(argument, node_source) in _FIND_WRITE_FLAGS
                for argument in arguments
            ):
                redirects = True
            views.append(
                _CommandView(
                    head=head,
                    text=text,
                    bodies=tuple(bodies),
                    redirects=redirects,
                )
            )
        return views
    except Exception:  # pragma: no cover - defensive: never break a command
        return None


def _strip_quoted(text: str) -> str:
    """Drop quoted spans: quoted arguments of shell commands are data."""
    return re.sub(r"'[^']*'|\"[^\"]*\"", " ", text)


def is_edit_like_command(command: str) -> bool:
    """True when *command* plausibly modifies workspace files."""
    text = command or ""
    if not text.strip():
        return False
    views = _collect_command_views(text)
    if not views:
        # No IR (shim unavailable) or no recognizable command context: keep the
        # conservative whole-text probe.
        return _matches_write(text)
    for view in views:
        if view.redirects:
            # A truncating redirect (``cat > src/a.js <<EOF``) is a write even
            # for an otherwise read-only command head.
            return True
        if view.head in _INTERPRETER_HEADS:
            # Quoted arguments and heredoc bodies ARE code for an interpreter:
            # ``python -c "p.write_text('x')"`` / ``python - <<'PY' ... PY``.
            probe = view.text
            if view.bodies:
                probe = probe + "\n" + "\n".join(view.bodies)
            if _matches_write(probe):
                return True
            continue
        if view.head in _READ_ONLY_HEADS:
            # ``grep -n "open(p, 'w')" src/a.py`` searches, it does not write.
            continue
        if _matches_write(_strip_quoted(view.text)):
            return True
    return False


def _skip_dir(name: str) -> bool:
    return name in _IGNORED_DIR_NAMES or name.endswith(".egg-info")


def _hash_file(path: str) -> str:
    hasher = xxhash.xxh64()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def snapshot_workspace(
    work_dir: str | Path | None,
) -> dict[str, tuple[int, int, str]] | None:
    """Return a bounded workspace snapshot, or ``None`` when unavailable.

    Maps POSIX relative path -> ``(size, mtime_ns, xxh64)`` where the digest is
    ``""`` for files above the hash-size cap (those fall back to stat compare).
    Returns ``None`` when *work_dir* is not a directory or the walk exceeds the
    file budget (callers then skip the advisory rather than guess).

    Bounds: at most ``_MAX_FILES`` files (beyond -> ``None``), files above
    ``_MAX_HASHABLE_FILE_BYTES`` or after the ``_MAX_TOTAL_HASH_BYTES`` budget
    are compared by ``(size, mtime_ns)`` only.  The content digest is always
    recomputed (no stat-based reuse) so a rapid same-size rewrite that keeps
    the coarse filesystem mtime is still recognised as a no-op.
    """
    if not work_dir:
        return None
    try:
        root = Path(str(work_dir))
        if not root.is_dir():
            return None
    except (OSError, ValueError):
        return None
    snapshot: dict[str, tuple[int, int, str]] = {}
    hashed_bytes = 0
    file_count = 0
    try:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(name for name in dirnames if not _skip_dir(name))
            for name in sorted(filenames):
                full = os.path.join(dirpath, name)
                try:
                    if os.path.islink(full):
                        continue
                    st = os.stat(full)
                except OSError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                file_count += 1
                if file_count > _MAX_FILES:
                    return None
                rel = os.path.relpath(full, root).replace("\\", "/")
                size = int(st.st_size)
                mtime = int(st.st_mtime_ns)
                digest = ""
                if (
                    size <= _MAX_HASHABLE_FILE_BYTES
                    and hashed_bytes + size <= _MAX_TOTAL_HASH_BYTES
                ):
                    try:
                        digest = _hash_file(full)
                        hashed_bytes += size
                    except OSError:
                        digest = ""
                snapshot[rel] = (size, mtime, digest)
    except OSError:
        return None
    return snapshot


def diff_workspace_snapshots(
    before: Mapping[str, tuple[int, int, str]],
    after: Mapping[str, tuple[int, int, str]],
) -> list[str]:
    """Return sorted relative paths added, removed or content-modified."""
    changed: list[str] = []
    for rel, meta in after.items():
        prev = before.get(rel)
        if prev is None:
            changed.append(rel)
            continue
        if prev == meta:
            continue
        # Prefer content digests when both sides were hashed (``sed -i``
        # rewrites an unchanged file, bumping mtime but not content).
        if prev[2] and meta[2]:
            if prev[2] != meta[2]:
                changed.append(rel)
            continue
        if prev[0] != meta[0] or prev[1] != meta[1]:
            changed.append(rel)
    for rel in before:
        if rel not in after:
            changed.append(rel)
    return sorted(changed)


def _path_outside_workspace(token: str, root: str | None) -> bool:
    """True when *token* is an absolute path outside *root* (``None`` = no root)."""
    text = token.strip().strip("'\"")
    if not text:
        return False
    lowered = text.lower()
    if lowered.startswith("/dev/") or lowered in ("nul", "/dev/null"):
        return False
    raw = text.replace("\\", "/")
    if raw.startswith("//"):
        # UNC network path: never the local workspace.
        return True
    drive_match = re.match(r"^/([A-Za-z])(?:/(.*))?$", raw)
    if drive_match and os.name == "nt":
        raw = f"{drive_match.group(1).upper()}:/{drive_match.group(2) or ''}"
    elif raw.startswith("/"):
        if os.name == "nt":
            # Git-Bash virtual POSIX paths (/tmp, /home, /usr, ...) are not
            # inside the Windows workspace drive tree.
            return True
    elif re.match(r"^[A-Za-z]:/", raw):
        if os.name != "nt":
            return True
        raw = raw[0].upper() + raw[1:]
    else:
        return False
    if root is None:
        return True
    try:
        candidate = os.path.normcase(os.path.abspath(raw))
        root_norm = os.path.normcase(os.path.abspath(root))
        return os.path.commonpath([candidate, root_norm]) != root_norm
    except (OSError, ValueError):
        return True


def _mask_command_words(command: str) -> str:
    """Blank out the executable command words in *command* (same length).

    The command word is a program to run, not a write target: an absolute
    interpreter path such as ``C:/.../.venv/Scripts/python.exe`` must not
    suppress the advisory just because it lives outside the workspace or
    inside a pruned ``.venv`` directory.
    """
    try:
        from kimix_native.shell_compat.models import NodeKind
        from kimix_native.shell_compat.parser import parse

        script = parse(command)
    except Exception:  # pragma: no cover - package half-installed
        return command
    source = getattr(script, "source", None) or command
    if source != command:
        return command
    chars = list(command)
    try:
        for node, node_source in _iter_command_nodes(script, source):
            if node.kind != NodeKind.COMMAND or node_source != command:
                continue
            word = getattr(node, "command_word", None)
            if word is None:
                continue
            start, end = word.span.start, word.span.end
            if 0 <= start < end <= len(chars):
                for index in range(start, end):
                    chars[index] = " "
    except Exception:  # pragma: no cover - defensive: never break a command
        return command
    return "".join(chars)


def should_skip_noop_warning(
    command: str, work_dir: str | Path | None = None
) -> bool:
    """True when *command* plausibly writes outside the snapshot scope.

    The snapshot deliberately skips pruned directories (VCS metadata,
    dependencies, caches, build output, scratch dirs) and cannot see files
    outside *work_dir*.  A command that targets one of those locations can
    legitimately exit 0 with no snapshot change, so the no-op advisory would
    be wrong.  Conservative: a true result only suppresses the advisory.
    """
    text = command or ""
    if not text.strip():
        return False
    scan = _mask_command_words(text)
    if _PRUNE_DIR_RE.search(scan):
        return True
    root: str | None = None
    if work_dir is not None:
        try:
            root = str(work_dir) or None
        except Exception:
            root = None
    for match in _ABS_PATH_RE.finditer(scan):
        token = match.group(0)
        if _path_outside_workspace(token, root):
            return True
    return False


def workspace_change_note(
    changed: list[str], *, max_listed: int = _MAX_LISTED_PATHS
) -> str:
    """Advisory text for an edit-like command's result (empty when N/A)."""
    if not changed:
        return EDIT_NOOP_WARNING
    listed = changed[:max_listed]
    extra = len(changed) - len(listed)
    listing = ", ".join(f"`{path}`" for path in listed)
    if extra > 0:
        listing += f" … (+{extra} more)"
    return f"[workspace-change] Changed file(s): {listing}"
