"""Backward-compatible re-exports for ``kimi_cli.utils.git_context``.

The implementation moved to :mod:`kimi_cli.utils.git_context` (Phase 3 §2.6)
so the main agent and explore subagents share one bounded collector.  This
module keeps the historical import surface (and patch points) working:
``kimi_cli.subagents.git_context._run_git`` is honored when tests patch it.
"""

from __future__ import annotations

from typing import Any

from kaos.path import KaosPath

from kimi_cli.utils import git_context as _utils_git_context
from kimi_cli.utils.git_context import (
    _ALLOWED_HOSTS,
    _parse_project_name,
    _run_git,
    _sanitize_remote_url,
)


async def collect_git_context(
    work_dir: KaosPath,
    *,
    include_diff_stat: bool = True,
    max_commits: int = 5,
    max_tokens: int = 250,
    **kwargs: Any,
) -> str:
    """See :func:`kimi_cli.utils.git_context.collect_git_context`.

    Honors tests/consumers that monkeypatch ``_run_git`` on this module.
    """
    runner = globals().get("_run_git")
    if runner is not _utils_git_context._run_git:
        return await _utils_git_context.collect_git_context(
            work_dir,
            include_diff_stat=include_diff_stat,
            max_commits=max_commits,
            max_tokens=max_tokens,
            _runner=runner,
            **kwargs,
        )
    return await _utils_git_context.collect_git_context(
        work_dir,
        include_diff_stat=include_diff_stat,
        max_commits=max_commits,
        max_tokens=max_tokens,
        **kwargs,
    )


__all__ = [
    "_ALLOWED_HOSTS",
    "_parse_project_name",
    "_run_git",
    "_sanitize_remote_url",
    "collect_git_context",
]
