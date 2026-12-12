"""CLI behavior for named and automatically named supervisor workflows."""

from __future__ import annotations

from typing import Any

import pytest

from kimix.cli_impl import commands
from kimix.utils import supervisor


def test_supervisor_generates_and_prints_blue_workflow_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = ["first line", "second line", "/end"]
    monkeypatch.setattr(commands, "_input", lambda _prompt, _arr: inputs.pop(0))
    monkeypatch.setattr(supervisor, "supervisor_workflow_exists", lambda name: False)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        "run_supervisor",
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    commands._cmd_supervisor(["supervisor"], [])

    output = capsys.readouterr().out
    assert len(calls) == 1
    name, requirement = calls[0]
    assert len(name) == 12
    assert all(character in "0123456789abcdef" for character in name)
    assert requirement == "first line\nsecond line"
    assert f"\x1b[34mSupervisor workflow name: {name}\x1b[0m" in output


def test_named_supervisor_resumes_without_requesting_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        commands,
        "_input",
        lambda _prompt, _arr: (_ for _ in ()).throw(AssertionError("input requested")),
    )
    monkeypatch.setattr(supervisor, "supervisor_workflow_exists", lambda name: name == "saved")
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        "run_supervisor",
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    commands._cmd_supervisor(["supervisor", "saved"], [])

    assert calls == [("saved", None)]
    assert "completed" in capsys.readouterr().out


def test_named_supervisor_failure_prints_resume_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(supervisor, "supervisor_workflow_exists", lambda _name: True)

    def fail_run(_name: str, _requirement: Any = None) -> None:
        raise ConnectionError("network unavailable")

    monkeypatch.setattr(supervisor, "run_supervisor", fail_run)

    commands._cmd_supervisor(["supervisor", "saved"], [])

    output = capsys.readouterr().out
    assert "network unavailable" in output
    assert "saved but incomplete" in output
    assert "/supervisor:saved" in output
    assert "temporary workflow state removed" not in output


def test_supervisor_cancel_does_not_create_workflow(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(commands, "_input", lambda _prompt, _arr: "/cancel")
    monkeypatch.setattr(supervisor, "supervisor_workflow_exists", lambda _name: False)
    called = False

    def record_run(*_args: Any, **_kwargs: Any) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(supervisor, "run_supervisor", record_run)
    commands._cmd_supervisor(["supervisor", "new"], [])

    assert called is False
    assert "No input provided" not in capsys.readouterr().out


def test_supervisor_rejects_invalid_name_before_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        commands,
        "_input",
        lambda _prompt, _arr: (_ for _ in ()).throw(AssertionError("input requested")),
    )
    commands._cmd_supervisor(["supervisor", "../escape"], [])

    assert "Supervisor names must start" in capsys.readouterr().out
