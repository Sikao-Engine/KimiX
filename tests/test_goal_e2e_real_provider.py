"""Real-provider e2e tests for ``/goal`` (light: A+E) and ``/goal:strict`` (A+E+D+F).

Loads provider configuration from ``C:/dev/opencode.json`` (or the path in
``KIMIX_E2E_PROVIDER_CONFIG``). No API keys are hardcoded. Skips cleanly when
``KIMIX_E2E_REAL_PROVIDER=0`` or when the provider file does not exist.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import orjson
import pytest
from kaos.path import KaosPath
from kimi_cli.config import cli_goal_mode, cli_goal_tier
from kimi_cli.soul.goal_verifier import MAX_VERIFIER_ROUNDS, run_readonly_goal_verifier
from kimi_cli.soul.verification_gate import GOAL_REPORT_FILENAME

from kimix import base
from kimix.utils.prompting import get_last_goal_report, prompt_async
from kimix.utils.session import _create_session_async, close_session_async

REAL_PROVIDER_ENV = "KIMIX_E2E_REAL_PROVIDER"
PROVIDER_CONFIG_ENV = "KIMIX_E2E_PROVIDER_CONFIG"
DEFAULT_PROVIDER_CONFIG = Path("C:/dev/opencode.json")
_E2E_TIMEOUT_S = 240.0


def _load_provider_config() -> dict[str, Any]:
    flag = os.getenv(REAL_PROVIDER_ENV, "").strip().lower()
    if flag in ("0", "false", "no"):
        pytest.skip(f"{REAL_PROVIDER_ENV} disabled")
    raw_path = os.getenv(PROVIDER_CONFIG_ENV, "").strip()
    cfg_path = Path(raw_path) if raw_path else DEFAULT_PROVIDER_CONFIG
    if not cfg_path.is_file():
        pytest.skip(f"provider config not found: {cfg_path}")
    data = orjson.loads(cfg_path.read_bytes())
    if not isinstance(data, dict):
        pytest.skip(f"provider config is not a JSON object: {cfg_path}")
    return data


def _init_git_repo(repo: Path, files: dict[str, str]) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=str(repo), check=True)
    subprocess.run(
        ["git", "config", "user.email", "e2e@example.com"], cwd=str(repo), check=True
    )
    subprocess.run(
        ["git", "config", "user.name", "E2E Test"], cwd=str(repo), check=True
    )
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"], cwd=str(repo), check=True
    )


def _session_dir(session: Any) -> Path | None:
    cli = getattr(session, "_cli", None)
    inner = getattr(cli, "session", None)
    raw = getattr(inner, "dir", None)
    return Path(str(raw)) if raw is not None else None


@pytest.mark.asyncio
async def test_goal_light_real_provider_e2e(tmp_path: Path) -> None:
    provider = _load_provider_config()
    repo = tmp_path / "repo_light"
    _init_git_repo(
        repo,
        {
            "calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "test_calc.py": (
                "from calc import add\n\n"
                "def test_add() -> None:\n"
                "    assert add(2, 3) == 5\n"
            ),
        },
    )
    # Ensure agent_readonly.json and provider are available in kimix.base.
    prev_provider = base._default_provider
    base._default_provider = dict(provider)
    session = await _create_session_async(
        work_dir=KaosPath(str(repo)),
        provider_dict=dict(provider),
        resume=False,
        anonymous=True,
    )
    pytest_cmd = f'"{sys.executable}" -m pytest'
    try:
        await prompt_async(
            f"Fix the bug in calc.py so add(a, b) returns the sum, then run `{pytest_cmd} test_calc.py` to verify.",
            session=session,
            info_print=False,
            format_output=True,
            timeout=_E2E_TIMEOUT_S,
            goal=True,
        )
        assert cli_goal_mode.get() is None
        assert cli_goal_tier.get() is None

        # Verify actual code fix on disk.
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "test_calc.py", "-q"],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

        report = get_last_goal_report(session)
        assert isinstance(report, dict), "Expected persisted goal completion report"
        assert report.get("goal_mode") == "light"
        assert report.get("status") == "VERIFIED", report
        assert report.get("verified_success") is True
        assert report.get("gate_exhausted") is False
        assert any(
            c.get("passed") for c in (report.get("verification_commands") or [])
        ), report

        sdir = _session_dir(session)
        assert sdir is not None
        report_file = sdir / GOAL_REPORT_FILENAME
        assert report_file.is_file()
        persisted = orjson.loads(report_file.read_bytes())
        assert persisted.get("status") == "VERIFIED"
    finally:
        await close_session_async(session)
        base._default_provider = prev_provider


@pytest.mark.asyncio
async def test_goal_strict_real_provider_e2e(tmp_path: Path) -> None:
    provider = _load_provider_config()
    repo = tmp_path / "repo_strict"
    _init_git_repo(
        repo,
        {
            "greet.py": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n",
            "test_greet.py": (
                "from greet import greet\n\n"
                "def test_greet_name() -> None:\n"
                "    assert greet('Alice') == 'Hello, Alice!'\n"
            ),
        },
    )
    prev_provider = base._default_provider
    base._default_provider = dict(provider)
    session = await _create_session_async(
        work_dir=KaosPath(str(repo)),
        provider_dict=dict(provider),
        resume=False,
        anonymous=True,
    )
    pytest_cmd = f'"{sys.executable}" -m pytest'
    try:
        await prompt_async(
            "Update greet(name) in greet.py so blank or whitespace-only names return "
            "'Hello, world!' (while normal names return 'Hello, <name>!'). Add a test "
            f"for blank/whitespace names in test_greet.py and run `{pytest_cmd} test_greet.py`.",
            session=session,
            info_print=False,
            format_output=True,
            timeout=_E2E_TIMEOUT_S,
            goal=True,
            goal_strict=True,
        )
        assert cli_goal_mode.get() is None
        assert cli_goal_tier.get() is None

        # Independently verify behavior.
        check = subprocess.run(
            [
                sys.executable,
                "-c",
                "from greet import greet; "
                "assert greet('Alice') == 'Hello, Alice!'; "
                "assert greet('') == 'Hello, world!'; "
                "assert greet('   ') == 'Hello, world!'; "
                "print('OK')",
            ],
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert check.returncode == 0, check.stdout + check.stderr

        report = get_last_goal_report(session)
        assert isinstance(report, dict), "Expected persisted goal completion report"
        assert report.get("goal_mode") == "strict"
        verifier = report.get("verifier_result")
        assert isinstance(verifier, dict), f"Expected verifier_result in strict mode: {report}"
        assert verifier.get("verdict") in ("PASS", "NEEDS_FIX", "INSUFFICIENT_EVIDENCE"), verifier
        assert 1 <= int(verifier.get("rounds_used") or 0) <= MAX_VERIFIER_ROUNDS
        assert not verifier.get("error"), f"Verifier hit error: {verifier}"

        # Status must stay strictly honest with verifier verdict.
        if verifier["verdict"] == "PASS":
            assert report.get("status") == "VERIFIED", report
        else:
            assert report.get("status") in ("UNVERIFIED", "FAILED"), report
    finally:
        await close_session_async(session)
        base._default_provider = prev_provider


@pytest.mark.asyncio
async def test_readonly_verifier_catches_incomplete_diff_real_provider(
    tmp_path: Path,
) -> None:
    provider = _load_provider_config()
    repo = tmp_path / "repo_verifier_catch"
    _init_git_repo(
        repo,
        {
            "greet.py": "def greet(name: str) -> str:\n    return f'Hello, {name}!'\n",
        },
    )
    # Introduce an incomplete change that misses the blank-name requirement.
    (repo / "greet.py").write_text(
        "def greet(name: str) -> str:\n    return f'Hello, {name.strip()}!'\n",
        encoding="utf-8",
    )
    prev_provider = base._default_provider
    base._default_provider = dict(provider)
    session = await _create_session_async(
        work_dir=KaosPath(str(repo)),
        provider_dict=dict(provider),
        resume=False,
        anonymous=True,
    )
    try:
        cli_session = session._cli.session
        result = await run_readonly_goal_verifier(
            "Update greet(name) in greet.py so blank or whitespace-only names return 'Hello, world!' "
            "and normal names return 'Hello, <name>!'. Add tests and run pytest.",
            parent_session=cli_session,
            work_dir=repo,
            evidence_summary="No verification commands were run this turn.",
            timeout_s=120.0,
        )
        assert not result.error, f"Verifier error: {result}"
        assert result.verdict in ("NEEDS_FIX", "INSUFFICIENT_EVIDENCE"), result
        for gap in result.gaps:
            if gap.path:
                assert gap.citation_verified in (True, False)
    finally:
        await close_session_async(session)
        base._default_provider = prev_provider
