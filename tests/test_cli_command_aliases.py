"""Tests for the short slash-command aliases /t, /g, /e, /super and /cl."""

from __future__ import annotations

import pytest

from kimix.cli_impl import commands, constants
from kimix.utils import supervisor


@pytest.mark.parametrize(
    ('alias', 'canonical'),
    [
        ('t', 'txt'),
        ('g', 'goal'),
        ('super', 'supervisor'),
        ('cpt', 'compact'),
        ('clr', 'clear'),
    ],
)
def test_short_aliases_are_registered(alias: str, canonical: str) -> None:
    assert commands._command_aliases[alias] == canonical
    assert commands._command_map[alias] is commands._command_map[canonical]
    assert alias in commands._command_map_keys


def test_txt_alias_reads_multiline_and_accepts_e_terminator(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = ['first line', 'second line', '/e']
    monkeypatch.setattr(commands, '_input', lambda _prompt, _arr: inputs.pop(0))

    text_arr: list[str] = []
    assert commands._command_map['t'](['t'], text_arr) == (None, False)
    assert text_arr == ['first line\nsecond line']
    output = capsys.readouterr().out
    assert '/e' in output
    assert '/cl' in output


@pytest.mark.parametrize('terminator', ['/end', '/e'])
def test_read_multi_line_accepts_end_alias(
    monkeypatch: pytest.MonkeyPatch, terminator: str
) -> None:
    inputs = ['line', terminator]
    monkeypatch.setattr(commands, '_input', lambda _prompt, _arr: inputs.pop(0))

    assert commands._read_multi_line([]) == (['line'], False)


@pytest.mark.parametrize('canceller', ['/cancel', '/cl'])
def test_read_multi_line_accepts_cancel_alias(
    monkeypatch: pytest.MonkeyPatch, canceller: str
) -> None:
    inputs = ['line', canceller]
    monkeypatch.setattr(commands, '_input', lambda _prompt, _arr: inputs.pop(0))

    assert commands._read_multi_line([]) == ([], True)


def test_cancel_alias_aborts_txt_input(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    inputs = ['ignored line', '/cl']
    monkeypatch.setattr(commands, '_input', lambda _prompt, _arr: inputs.pop(0))

    text_arr: list[str] = []
    assert commands._command_map['t'](['t'], text_arr) == (None, False)
    assert text_arr == []
    assert '/cl' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('command', 'task_split'),
    [
        ('plan', ['plan', 'plan.md']),
        ('supervisor', ['supervisor']),
        ('txt', ['txt']),
    ],
)
def test_multiline_prompts_document_cancel_alias(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
    task_split: list[str],
) -> None:
    monkeypatch.setattr(commands, '_read_multi_line', lambda _arr: ([], False))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)

    assert commands._command_map[command](task_split, []) == (None, False)
    assert '/cl' in capsys.readouterr().out


def test_super_alias_resumes_named_workflow(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        supervisor, 'supervisor_workflow_exists', lambda name: name == 'saved'
    )
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    assert commands._command_map['super'](['super', 'saved'], []) == (None, False)
    assert calls == [('saved', None)]
    assert 'completed' in capsys.readouterr().out


def test_super_alias_new_workflow_accepts_e_terminator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = ['do the task', '/e']
    monkeypatch.setattr(commands, '_input', lambda _prompt, _arr: inputs.pop(0))
    monkeypatch.setattr(supervisor, 'supervisor_workflow_exists', lambda _name: False)
    calls: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        supervisor,
        'run_supervisor',
        lambda name, requirement=None: calls.append((name, requirement)),
    )

    assert commands._command_map['super'](['super'], []) == (None, False)
    assert len(calls) == 1
    assert calls[0][1] == 'do the task'


def test_txt_split_recognizes_alias_commands() -> None:
    lines = ['text', '/t', '/super']
    assert commands._split_text(lines, commands._command_map_keys) == [
        'text',
        '/t',
        '/super',
    ]


def test_help_documents_short_aliases() -> None:
    help_text = constants.HELP_STR
    assert '/txt (or /t)' in help_text
    assert '/goal (or /g)' in help_text
    assert '/supervisor[:<name>] (or /super[:<name>])' in help_text
    assert '/end or /e' in help_text
    assert 'cancel with /cancel or /cl' in help_text
