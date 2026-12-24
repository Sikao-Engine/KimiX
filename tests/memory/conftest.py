"""Shared fixtures for RepoMem tests (isolated temp Git repositories)."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(cwd),
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    )
    return proc.stdout.strip()


@pytest.fixture
def git_repo_factory(tmp_path: Path) -> Callable[..., Path]:
    """Create isolated git repositories on local disk with an initial commit."""

    counter = {"n": 0}

    def _make(name: str | None = None, files: dict[str, str] | None = None, commit: bool = True) -> Path:
        counter["n"] += 1
        repo = tmp_path / (name or f"repo_{counter['n']}")
        repo.mkdir(parents=True, exist_ok=True)
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "repomem-test@example.com")
        _git(repo, "config", "user.name", "RepoMem Test")
        _git(repo, "config", "commit.gpgsign", "false")
        _git(repo, "config", "core.autocrlf", "false")
        _git(repo, "branch", "-M", "main")
        content = files if files is not None else {
            "mod.py": (
                "def alpha():\n"
                "    x = 1\n"
                "    return x\n"
                "\n"
                "def beta():\n"
                "    y = 2\n"
                "    return y\n"
            )
        }
        for rel, text in content.items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8", newline="\n")
        if commit:
            _git(repo, "add", "-A")
            _git(repo, "commit", "-qm", "initial")
        return repo

    return _make


def git_cmd(cwd: Path, *args: str) -> str:
    return _git(cwd, *args)
