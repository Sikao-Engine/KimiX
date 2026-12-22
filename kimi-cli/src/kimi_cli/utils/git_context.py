"""Shared git repository context helpers (Phase 3 §2.6).

Generalized from ``kimi_cli.subagents.git_context`` so both the main agent
(startup orientation) and explore subagents share one bounded implementation.
``collect_git_context`` returns a compact ``<git-context>`` block capped at
``max_tokens`` (default 250) with branch, dirty files, recent commits and an
optional diff stat.  On-demand helpers cover blame ranges, file history and
changed files.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import urlparse

import regex as re

import kaos
from kaos.path import KaosPath
from kosong.tooling import ToolError

from kimi_cli.utils.logging import logger
from kimi_cli.utils.subprocess_cleanup import close_pipe_transports, reap_process
from kimi_cli.utils.tokens import count_tokens

_TIMEOUT = 5.0
_MAX_DIRTY_FILES = 20
_DEFAULT_MAX_TOKENS = 250


async def collect_git_context(
    work_dir: KaosPath,
    *,
    include_diff_stat: bool = True,
    max_commits: int = 5,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    _runner: Any | None = None,
) -> str:
    """Collect git context information for an agent session.

    Returns a formatted ``<git-context>`` block, or an empty string if the
    directory is not a git repository or all git commands fail.  Every git
    command is individually guarded so a single failure never breaks the
    whole collection; output is bounded to ``max_tokens``.
    """
    cwd = str(work_dir)
    run_git = _runner if _runner is not None else _run_git

    # Quick check: is this a git repo?
    if await run_git(["rev-parse", "--is-inside-work-tree"], cwd) is None:
        return ""

    commit_args = ["log", f"-{max(1, max_commits)}", "--format=%h %s"]
    tasks: list[Any] = [
        run_git(["remote", "get-url", "origin"], cwd),
        run_git(["branch", "--show-current"], cwd),
        run_git(["status", "--porcelain"], cwd),
        run_git(commit_args, cwd),
    ]
    if include_diff_stat:
        tasks.append(run_git(["diff", "--stat"], cwd))
        tasks.append(run_git(["diff", "--cached", "--stat"], cwd))
    results = await asyncio.gather(*tasks)
    remote_url, branch, dirty_raw, log_raw = results[:4]
    diff_unstaged = results[4] if include_diff_stat else None
    diff_staged = results[5] if include_diff_stat else None

    sections: list[str] = []
    sections.append(f"Working directory: {cwd}")

    # Remote origin & project name
    if remote_url:
        safe_url = _sanitize_remote_url(remote_url)
        if safe_url:
            sections.append(f"Remote: {safe_url}")
        project = _parse_project_name(remote_url)
        if project:
            sections.append(f"Project: {project}")

    # Current branch
    if branch:
        sections.append(f"Branch: {branch}")

    # Dirty files
    if dirty_raw is not None:
        dirty_lines = [line for line in dirty_raw.splitlines() if line.strip()]
        if dirty_lines:
            total = len(dirty_lines)
            shown = dirty_lines[:_MAX_DIRTY_FILES]
            header = f"Dirty files ({total}):"
            body = "\n".join(f"  {line}" for line in shown)
            if total > _MAX_DIRTY_FILES:
                body += f"\n  ... and {total - _MAX_DIRTY_FILES} more"
            sections.append(f"{header}\n{body}")

    # Recent commits
    if log_raw:
        log_lines = [line for line in log_raw.splitlines() if line.strip()]
        if log_lines:
            body = "\n".join(f"  {line[:200]}" for line in log_lines)
            sections.append(f"Recent commits:\n{body}")

    # Diff stat (bounded)
    if include_diff_stat:
        diff_lines: list[str] = []
        for raw in (diff_unstaged, diff_staged):
            if not raw:
                continue
            for line in raw.splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("0 files changed"):
                    continue
                if stripped not in diff_lines:
                    diff_lines.append(stripped[:120])
        if diff_lines:
            body = "\n".join(f"  {line}" for line in diff_lines[:8])
            sections.append(f"Diff stat:\n{body}")

    if len(sections) <= 1:
        # Only the working directory line — nothing useful collected
        return ""

    content = "\n".join(sections)
    wrapped = f"<git-context>\n{content}\n</git-context>"
    return _bound_context(sections, max_tokens=max_tokens, wrapped=wrapped)


def _bound_context(sections: list[str], *, max_tokens: int, wrapped: str) -> str:
    """Trim sections until the rendered block fits ``max_tokens``."""
    if max_tokens <= 0 or count_tokens(wrapped) <= max_tokens:
        return wrapped

    def _render(parts: list[str]) -> str:
        return f"<git-context>\n" + "\n".join(parts) + "\n</git-context>"

    parts = list(sections)
    # 1. Drop diff stat (lowest-value section) when over budget.
    parts = [p for p in parts if not p.startswith("Diff stat:")]
    if count_tokens(_render(parts)) <= max_tokens:
        return _render(parts)
    # 2. Trim recent commits lines.
    for idx, part in enumerate(parts):
        if part.startswith("Recent commits:"):
            header, _, body = part.partition("\n")
            lines = body.splitlines()
            for keep in (3, 2, 1):
                if len(lines) > keep:
                    parts[idx] = header + "\n" + "\n".join(lines[:keep])
                    if count_tokens(_render(parts)) <= max_tokens:
                        return _render(parts)
            break
    # 3. Trim dirty file lines while keeping the summary marker.
    for idx, part in enumerate(parts):
        if part.startswith("Dirty files ("):
            header, _, body = part.partition("\n")
            lines = body.splitlines()
            marker = lines[-1] if lines and "more" in lines[-1] else ""
            file_lines = lines[:-1] if marker else lines
            for keep in (10, 6, 3, 1):
                truncated = file_lines[:keep]
                if marker:
                    truncated.append(marker)
                parts[idx] = header + "\n" + "\n".join(truncated)
                if count_tokens(_render(parts)) <= max_tokens:
                    return _render(parts)
            break
    # 4. Drop optional remote/project lines if still over.
    parts = [p for p in parts if not (p.startswith("Remote:") or p.startswith("Project:"))]
    if count_tokens(_render(parts)) <= max_tokens:
        return _render(parts)
    # 5. Hard truncation fallback (keep working dir + first line).
    minimal = parts[:2]
    text = _render(minimal)
    while count_tokens(text) > max_tokens and len(minimal) > 1:
        minimal.pop()
        text = _render(minimal)
    return text


async def _run_git(args: list[str], cwd: str, timeout: float = _TIMEOUT) -> str | None:
    """Run a single git command via kaos.exec and return stripped stdout, or None on failure.

    Uses ``git -C <cwd>`` so the command runs in the specified directory
    regardless of the kaos backend's current working directory.  Works
    transparently on both local and remote (SSH) backends.
    """
    proc = None
    try:
        proc = await kaos.exec("git", "-C", cwd, *args)
        proc.stdin.close()
        stdout_bytes = await asyncio.wait_for(proc.stdout.read(-1), timeout=timeout)
        exit_code = await asyncio.wait_for(proc.wait(), timeout=timeout)
        if exit_code != 0:
            return None
        return stdout_bytes.decode("utf-8", errors="replace").strip()
    except TimeoutError:
        logger.debug("git {args} timed out after {t}s", args=args, t=timeout)
        if proc is not None:
            await reap_process(proc, kill=True, timeout=5)
        return None
    except Exception:
        logger.debug("git {args} failed", args=args)
        if proc is not None:
            await reap_process(proc, kill=True, timeout=5)
        return None
    finally:
        # stderr is never read here: release every pipe transport once the child
        # is done so none of them can outlive the event loop that owns it.
        if proc is not None:
            close_pipe_transports(proc)


# ── on-demand helpers ───────────────────────────────────────────────────────


async def git_blame_range(
    work_dir: KaosPath | str,
    file_path: str,
    start_line: int,
    end_line: int,
    *,
    max_lines: int = 60,
) -> str | None:
    """Return a compact ``git blame`` for ``file_path:start-end`` (or None)."""
    try:
        start = max(1, int(start_line))
        end = max(start, int(end_line))
        args = [
            "blame",
            "-L",
            f"{start},{end}",
            "--date=short",
            "--",
            file_path,
        ]
        out = await _run_git(args, str(work_dir))
        if out is None:
            return None
        lines = out.splitlines()
        if len(lines) > max_lines:
            lines = lines[:max_lines] + [f"... ({len(lines) - max_lines} more lines)"]
        return "\n".join(line[:200] for line in lines)
    except Exception:
        return None


async def git_file_history(
    work_dir: KaosPath | str,
    file_path: str,
    *,
    max_commits: int = 10,
) -> str | None:
    """Return recent commit history for *file_path* (or None)."""
    try:
        args = [
            "log",
            "--follow",
            f"-{max(1, max_commits)}",
            "--date=short",
            "--format=%h %ad %s",
            "--",
            file_path,
        ]
        out = await _run_git(args, str(work_dir))
        if out is None:
            return None
        lines = [line[:200] for line in out.splitlines() if line.strip()]
        return "\n".join(lines) if lines else None
    except Exception:
        return None


async def git_changed_files(
    work_dir: KaosPath | str,
    *,
    include_untracked: bool = True,
) -> list[str]:
    """Return workspace-relative paths changed in the working tree."""
    try:
        out = await _run_git(["status", "--porcelain"], str(work_dir))
        if out is None:
            return []
        changed: list[str] = []
        for line in out.splitlines():
            if len(line) < 3:
                continue
            # ``_run_git`` strips leading whitespace from the first porcelain
            # line, so slice after the two status columns and lstrip.
            status = line[:2]
            if not include_untracked and "?" in status:
                continue
            path_text = line[2:].strip()
            if " -> " in path_text:
                path_text = path_text.split(" -> ", 1)[1].strip()
            path_text = path_text.strip('"').replace("\\", "/")
            if path_text and path_text not in changed:
                changed.append(path_text)
        return changed
    except Exception:
        return []


# ── remote URL helpers ──────────────────────────────────────────────────────

# Well-known public hosts whose remote URLs are safe to surface and
# recognizable enough for the model to infer project ecosystem context.
_ALLOWED_HOSTS = (
    "github.com",
    "gitlab.com",
    "gitee.com",
    "bitbucket.org",
    "codeberg.org",
    "sr.ht",
)


def _sanitize_remote_url(remote_url: str) -> str | None:
    """Return the remote URL if it points to a well-known public host.

    Credentials are stripped from HTTPS URLs.

    Recognizable remote URLs help orient the agent within the broader project
    ecosystem (e.g. issue tracker conventions, CI patterns).  Self-hosted or
    unrecognized hosts are excluded to avoid leaking internal infrastructure.
    """
    # SSH format: git@host:owner/repo.git — no credentials possible
    for host in _ALLOWED_HOSTS:
        if re.match(rf"^git@{re.escape(host)}:", remote_url):
            return remote_url

    # HTTPS format: parse hostname exactly, strip userinfo
    try:
        parsed = urlparse(remote_url)
        _ = parsed.port  # raises ValueError on malformed port like :443.evil
    except ValueError:
        return None
    if parsed.hostname in _ALLOWED_HOSTS:
        # Rebuild without userinfo: https://host[:port]/path
        port_part = f":{parsed.port}" if parsed.port else ""
        return f"https://{parsed.hostname}{port_part}{parsed.path}"

    return None


def _parse_project_name(remote_url: str) -> str | None:
    """Extract ``owner/repo`` from a git remote URL.

    Supports typical SSH (e.g. ``git@github.com:owner/repo.git``,
    ``git@gitlab.com:owner/repo.git``) and HTTPS
    (``https://github.com/owner/repo.git``,
    ``https://gitee.com/owner/repo.git``) formats by taking the
    trailing ``owner/repo`` component regardless of host.
    """
    # SSH format: git@host:owner/repo.git
    m = re.search(r":([^/]+/[^/]+?)(?:\.git)?$", remote_url)
    if m:
        return m.group(1)
    # HTTPS format: https://host/owner/repo.git
    m = re.search(r"/([^/]+/[^/]+?)(?:\.git)?$", remote_url)
    if m:
        return m.group(1)
    return None
