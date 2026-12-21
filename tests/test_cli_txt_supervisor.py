"""Tests for running multiple /supervisor blocks inside one /txt scope."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from kimix.cli_impl import commands
from kimix.utils import supervisor


def _fake_input(script: list[str]) -> Callable[..., str]:
    """Pop queued text_array chunks first, then lines from the scripted stdin."""

    def fake_input(_text: str = '', text_arr: list[str] | None = None) -> str:
        if text_arr:
            return text_arr.pop(0)
        if not script:
            raise AssertionError('interactive input requested')
        return script.pop(0)

    return fake_input


def _drain_queue(text_arr: list[str]) -> list[str]:
    """Dispatch queued chunks like the CLI main loop; return unknown commands."""
    unknown: list[str] = []
    while text_arr:
        input_str = text_arr.pop(0)
        if len(input_str) == 0:
            continue
        assert input_str[0] == '/', f'not a command chunk: {input_str!r}'
        task = input_str[1:]
        split_idx = task.strip().find(':')
        if split_idx >= 0:
            task_split = [task[:split_idx], task[split_idx + 1:]]
        else:
            task_split = [task]
        handler = commands._command_map.get(task_split[0], commands._cmd_unknown)
        if handler is commands._cmd_unknown:
            unknown.append(input_str)
        new_input, should_break = handler(task_split, text_arr)
        assert not should_break
        assert new_input is None
    return unknown


def test_split_text_recognizes_colon_parameterized_supervisor_commands() -> None:
    lines = ['prompt', '/supervisor:first', 'task one', '/super:second', 'task two']
    assert commands._split_text(lines, commands._command_map_keys) == [
        'prompt',
        '/supervisor:first',
        'task one',
        '/super:second',
        'task two',
    ]


def test_txt_queues_terminated_blocks_for_multiple_supervisors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = ['/supervisor:first', 'task one', '/supervisor:second', 'task two', '/end']
    monkeypatch.setattr(commands, '_input', _fake_input(script))

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)

    assert text_arr == [
        '/supervisor:first',
        'task one',
        '/end',
        '/supervisor:second',
        'task two',
        '/end',
    ]


def test_multiple_supervisors_run_in_one_txt_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [
        '/supervisor:first',
        'task one',
        '/supervisor:second',
        'task two',
        '/end',
    ]
    monkeypatch.setattr(commands, '_input', _fake_input(script))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)
    unknown = _drain_queue(text_arr)

    assert unknown == []
    assert calls == [('first', 'task one'), ('second', 'task two')]


def test_txt_supervisor_keeps_multiline_requirement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = [
        '/supervisor:first',
        'line one',
        'line two',
        '/super:second',
        'other task',
        '/end',
    ]
    monkeypatch.setattr(commands, '_input', _fake_input(script))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)
    _drain_queue(text_arr)

    assert calls == [('first', 'line one\nline two'), ('second', 'other task')]


def test_txt_supervisor_without_text_does_not_block(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = ['/supervisor:first', '/supervisor:second', '/end']
    monkeypatch.setattr(commands, '_input', _fake_input(script))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)
    calls: list[Any] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)
    _drain_queue(text_arr)

    assert calls == []
    assert capsys.readouterr().out.count('No input provided for supervisor.') == 2


def test_txt_resumed_supervisor_discards_its_queued_block(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = [
        '/supervisor:saved',
        'ignored text',
        '/supervisor:new',
        'new requirement',
        '/end',
    ]
    monkeypatch.setattr(commands, '_input', _fake_input(script))
    monkeypatch.setattr(
        supervisor, 'supervisor_workflow_exists', lambda name: name == 'saved'
    )
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)
    unknown = _drain_queue(text_arr)

    assert unknown == []
    assert calls == [('saved', None), ('new', 'new requirement')]
    assert 'Unrecognized command' not in capsys.readouterr().out


def test_supervisor_queued_input_stops_at_next_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    text_arr = ['first requirement', '/supervisor:second', 'second requirement']
    commands._cmd_supervisor(['supervisor', 'first'], text_arr)

    assert calls == [('first', 'first requirement')]
    assert text_arr == ['/supervisor:second', 'second requirement']


def test_supervisor_queued_input_stops_when_queue_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(commands, '_input', lambda *_args: (_ for _ in ()).throw(AssertionError('interactive input requested')))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    text_arr = ['only requirement']
    commands._cmd_supervisor(['supervisor', 'first'], text_arr)

    assert calls == [('first', 'only requirement')]
    assert text_arr == []


def test_txt_scope_rejects_plan_and_quits_immediately(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = ['/supervisor:first', 'task one', '/plan:plan.md', 'never read', '/end']
    monkeypatch.setattr(commands, '_input', _fake_input(script))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)

    assert text_arr == []
    assert script == ['never read', '/end']
    assert '/plan is not allowed in /txt scope' in capsys.readouterr().out


def test_txt_scope_rejects_bare_plan_without_end(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = ['/plan']
    monkeypatch.setattr(commands, '_input', _fake_input(script))

    text_arr: list[str] = []
    commands._cmd_txt(['txt'], text_arr)

    assert text_arr == []
    assert script == []
    assert 'plan mode requires interactive confirmation' in capsys.readouterr().out
