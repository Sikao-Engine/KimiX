from __future__ import annotations

from pathlib import Path

import orjson
import pytest

import kimix.base as base
import kimix.utils._globals as _globals
import kimix.utils.config as kimix_config
from kimix.cli_impl import commands


@pytest.fixture
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "new_config.json"
    path.write_bytes(
        orjson.dumps(
            {
                "type": "openai",
                "model": "test-model",
                "max_context_size": 128000,
                "url": "https://example.com/v1",
                "api_key": "sk-test",
            }
        )
    )
    return path


@pytest.fixture(autouse=True)
def restore_base_globals():
    """Snapshot/restore the process-wide provider globals around each test."""
    old_provider = base._default_provider
    old_sub_providers = base._default_sub_providers
    old_session = _globals._default_session
    old_role = _globals._default_role
    yield
    base._default_provider = old_provider
    base._default_sub_providers = old_sub_providers
    _globals._default_session = old_session
    _globals._default_role = old_role


def test_config_command_requires_argument(capsys):
    result, should_break = commands._cmd_config(["config"], [])
    assert (result, should_break) == (None, False)
    assert "Command must be /config:<path.json>" in capsys.readouterr().out


def test_config_command_rejects_missing_file(tmp_path, monkeypatch, capsys):
    closed: list = []
    monkeypatch.setattr(commands, "get_default_session", lambda: object())
    monkeypatch.setattr(commands, "close_session", lambda s: closed.append(s))

    missing = tmp_path / "does_not_exist.json"
    result, should_break = commands._cmd_config(["config", str(missing)], [])

    assert (result, should_break) == (None, False)
    assert "Config file not found" in capsys.readouterr().out
    # The running session must NOT be destroyed for a bad path.
    assert closed == []


def test_config_command_rejects_invalid_json(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    closed: list = []
    monkeypatch.setattr(commands, "get_default_session", lambda: object())
    monkeypatch.setattr(commands, "close_session", lambda s: closed.append(s))

    result, should_break = commands._cmd_config(["config", str(bad)], [])

    assert (result, should_break) == (None, False)
    assert "Invalid JSON in config file" in capsys.readouterr().out
    assert closed == []


def test_config_command_rejects_non_object_json(tmp_path, monkeypatch, capsys):
    bad = tmp_path / "list.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    closed: list = []
    monkeypatch.setattr(commands, "get_default_session", lambda: object())
    monkeypatch.setattr(commands, "close_session", lambda s: closed.append(s))

    result, should_break = commands._cmd_config(["config", str(bad)], [])

    assert (result, should_break) == (None, False)
    assert "non-empty JSON object" in capsys.readouterr().out
    assert closed == []


def test_config_command_reloads_config_and_recreates_session(
    config_file, monkeypatch, capsys
):
    old_session = object()
    closed: list = []
    created: list = []
    init_calls: list[dict] = []

    monkeypatch.setattr(commands, "get_default_session", lambda: old_session)
    monkeypatch.setattr(commands, "close_session", lambda s: closed.append(s))
    monkeypatch.setattr(
        commands, "_create_default_session", lambda resume=True: created.append(resume)
    )

    def fake_init(config_path=None, config_json=None, **kwargs):
        init_calls.append({"config_path": config_path, **kwargs})
        # Mirror the real init(): load the provider from the config file.
        base.set_default_provider(orjson.loads(Path(config_path).read_bytes()))

    monkeypatch.setattr(kimix_config, "init", fake_init)

    # Stale provider/sub-provider state from the old config must be cleared.
    base.set_default_provider({"model": "old-model"})
    base.set_default_sub_providers([{"role": "sub_agent", "model": "old-sub"}])
    base.set_default_yolo(False)
    base.set_default_thinking(False)

    result, should_break = commands._cmd_config(["config", str(config_file)], [])

    assert (result, should_break) == (None, False)

    # 1. Old default session destroyed.
    assert closed == [old_session]
    assert _globals._default_session is None
    assert _globals._default_role is None

    # 2. Config reloaded from the new file, preserving runtime flags.
    assert len(init_calls) == 1
    call = init_calls[0]
    assert Path(call["config_path"]) == config_file
    assert call["yolo"] is False
    assert call["think"] is False
    assert base._default_provider is not None
    assert base._default_provider["model"] == "test-model"
    # Stale sub-providers from the old config were cleared before reload.
    assert base._default_sub_providers == []

    # 3. A fresh (non-resumed) default session was created.
    assert created == [False]

    out = capsys.readouterr().out
    assert "Config reloaded from" in out
    assert "test-model" in out


def test_config_command_reports_failure_when_no_provider_loaded(
    config_file, monkeypatch, capsys
):
    monkeypatch.setattr(commands, "get_default_session", lambda: None)
    monkeypatch.setattr(commands, "close_session", lambda s: None)
    created: list = []
    monkeypatch.setattr(
        commands, "_create_default_session", lambda resume=True: created.append(resume)
    )
    # init() that loads nothing (e.g. empty provider section).
    monkeypatch.setattr(kimix_config, "init", lambda **kwargs: None)

    result, should_break = commands._cmd_config(["config", str(config_file)], [])

    assert (result, should_break) == (None, False)
    assert "No provider config loaded from" in capsys.readouterr().out
    # No session is created when the config failed to load a provider.
    assert created == []


def test_config_command_registered_in_command_map():
    assert commands._command_map["config"] is commands._cmd_config
    assert "config" in commands._command_map_keys
    assert commands._command_arg_types["config"] == "file"


def test_config_command_resolves_relative_path(config_file, monkeypatch, capsys):
    """A relative path is resolved against the current working directory."""
    monkeypatch.chdir(config_file.parent)
    monkeypatch.setattr(commands, "get_default_session", lambda: None)
    created: list = []
    monkeypatch.setattr(
        commands, "_create_default_session", lambda resume=True: created.append(resume)
    )
    init_calls: list[dict] = []

    def fake_init(config_path=None, **kwargs):
        init_calls.append({"config_path": config_path})
        base.set_default_provider(orjson.loads(Path(config_path).read_bytes()))

    monkeypatch.setattr(kimix_config, "init", fake_init)

    result, should_break = commands._cmd_config(["config", config_file.name], [])

    assert (result, should_break) == (None, False)
    assert len(init_calls) == 1
    assert Path(init_calls[0]["config_path"]) == config_file
    assert created == [False]
    assert "Config reloaded from" in capsys.readouterr().out


def _patch_reload(monkeypatch, init_calls: list[dict]):
    """Stub out session teardown/recreation and config init for _cmd_config."""
    monkeypatch.setattr(commands, "get_default_session", lambda: None)
    created: list = []
    monkeypatch.setattr(
        commands, "_create_default_session", lambda resume=True: created.append(resume)
    )

    def fake_init(config_path=None, **kwargs):
        init_calls.append({"config_path": config_path})
        base.set_default_provider(orjson.loads(Path(config_path).read_bytes()))

    monkeypatch.setattr(kimix_config, "init", fake_init)
    return created


def test_config_command_searches_parent_directories(tmp_path, monkeypatch, capsys):
    """A bare filename is found recursively in a parent directory of CWD."""
    config_file = tmp_path / "parent_config.json"
    config_file.write_bytes(
        orjson.dumps(
            {
                "type": "openai",
                "model": "parent-model",
                "max_context_size": 128000,
                "url": "https://example.com/v1",
                "api_key": "sk-test",
            }
        )
    )
    nested = tmp_path / "sub" / "dir"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)

    init_calls: list[dict] = []
    created = _patch_reload(monkeypatch, init_calls)

    result, should_break = commands._cmd_config(["config", config_file.name], [])

    assert (result, should_break) == (None, False)
    assert len(init_calls) == 1
    assert Path(init_calls[0]["config_path"]) == config_file.resolve()
    assert created == [False]
    out = capsys.readouterr().out
    assert "Config reloaded from" in out
    assert "parent-model" in out


def test_config_command_cwd_wins_over_parent(tmp_path, monkeypatch, capsys):
    """When the file exists in both CWD and a parent, the CWD copy wins."""
    parent_config = tmp_path / "dup_config.json"
    parent_config.write_bytes(orjson.dumps({"model": "parent-model"}))
    nested = tmp_path / "sub"
    nested.mkdir()
    cwd_config = nested / "dup_config.json"
    cwd_config.write_bytes(orjson.dumps({"model": "cwd-model"}))
    monkeypatch.chdir(nested)

    init_calls: list[dict] = []
    created = _patch_reload(monkeypatch, init_calls)

    result, should_break = commands._cmd_config(["config", "dup_config.json"], [])

    assert (result, should_break) == (None, False)
    assert len(init_calls) == 1
    assert Path(init_calls[0]["config_path"]) == cwd_config.resolve()
    assert created == [False]
    out = capsys.readouterr().out
    assert "cwd-model" in out


def test_config_command_not_found_anywhere(tmp_path, monkeypatch, capsys):
    """A name missing from CWD and every parent reports 'not found'."""
    monkeypatch.chdir(tmp_path)
    closed: list = []
    monkeypatch.setattr(commands, "get_default_session", lambda: object())
    monkeypatch.setattr(commands, "close_session", lambda s: closed.append(s))

    result, should_break = commands._cmd_config(
        ["config", "no_such_config_xyz_123.json"], []
    )

    assert (result, should_break) == (None, False)
    assert "Config file not found" in capsys.readouterr().out
    # The running session must NOT be destroyed for a bad path.
    assert closed == []
