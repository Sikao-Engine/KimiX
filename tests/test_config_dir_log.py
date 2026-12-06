"""Tests for logging the active config directory on kimix startup."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import orjson
import pytest

import kimix.base as base
import kimix.ui.printing as printing
import kimix.utils._globals as _globals
import kimix.utils.config as config_mod
from kimix.cli_impl import args as args_mod


def _write_provider_config(path: Path, model: str = "test-model", **extra: Any) -> Path:
    payload: dict[str, Any] = {
        "type": "openai_legacy",
        "model": model,
        "max_context_size": 128000,
        "url": "https://example.com/v1",
        "api_key": "sk-test",
        **extra,
    }
    path.write_bytes(orjson.dumps(payload))
    return path


@pytest.fixture(autouse=True)
def _restore_globals():
    """Restore process-wide config globals modified by init()."""
    old_provider = base._default_provider
    old_sub_providers = list(base._default_sub_providers)
    old_skill_dirs = list(base._default_skill_dirs)
    old_session = _globals._default_session
    old_color = base._colorful_print
    old_print_color = printing._colorful_print
    yield
    base._default_provider = old_provider
    base._default_sub_providers = old_sub_providers
    base._default_skill_dirs = old_skill_dirs
    _globals._default_session = old_session
    base._colorful_print = old_color
    printing._colorful_print = old_print_color


def _capture_debug(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    messages: list[str] = []
    monkeypatch.setattr(printing, "print_debug", messages.append)
    return messages


def test_init_with_explicit_config_path_logs_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    cfg_file = _write_provider_config(cfg_dir / "custom.json", model="my-model")
    messages = _capture_debug(monkeypatch)

    config_mod.init(config_path=cfg_file, colorful_print=False)

    expected = f"Config dir: {cfg_dir.resolve()} (custom.json)"
    assert expected in messages
    assert "Provider model: my-model" in messages
    assert messages.index(expected) < messages.index("Provider model: my-model")


def test_init_with_relative_config_in_parent_dir_logs_resolved_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = _write_provider_config(tmp_path / "shared.json", model="parent-model")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    monkeypatch.chdir(nested)
    messages = _capture_debug(monkeypatch)

    config_mod.init(config_path="shared.json", colorful_print=False)

    expected = f"Config dir: {cfg_file.parent.resolve()} (shared.json)"
    assert expected in messages


def test_init_default_fallback_logs_default_config_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pkg = tmp_path / "kimix_pkg"
    fake_utils = fake_pkg / "utils"
    fake_utils.mkdir(parents=True)
    _write_provider_config(fake_pkg / "default_config.json", model="default-model")
    monkeypatch.setattr(config_mod, "__file__", str(fake_utils / "config.py"))
    messages = _capture_debug(monkeypatch)

    config_mod.init(config_path=None, colorful_print=False)

    expected = f"Config dir: {fake_pkg.resolve()} (default_config.json)"
    assert expected in messages
    assert "Provider model: default-model" in messages


def test_init_inline_config_json_does_not_log_config_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    messages = _capture_debug(monkeypatch)
    inline = orjson.dumps(
        {
            "type": "openai_legacy",
            "model": "inline-model",
            "max_context_size": 128000,
            "url": "https://example.com/v1",
            "api_key": "sk-test",
        }
    ).decode("utf-8")

    config_mod.init(config_json=inline, colorful_print=False)

    assert not any(m.startswith("Config dir:") for m in messages)
    assert "Provider model: inline-model" in messages


def test_config_dir_logged_before_sub_provider_link_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_provider_config(tmp_path / "sub.json", model="sub-model")
    main_file = _write_provider_config(
        tmp_path / "main.json",
        model="main-model",
        sub_providers=[{"role": "sub_agent", "json": "sub.json"}],
    )
    messages = _capture_debug(monkeypatch)

    config_mod.init(config_path=main_file, colorful_print=False)

    config_dir_msg = f"Config dir: {tmp_path.resolve()} (main.json)"
    link_msgs = [m for m in messages if m.startswith("Sub_provider config link resolved:")]
    assert config_dir_msg in messages
    assert len(link_msgs) == 1
    assert messages.index(config_dir_msg) < messages.index(link_msgs[0])


def test_cli_set_arg_logs_config_dir_on_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = _write_provider_config(tmp_path / "cli_cfg.json", model="cli-model")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["kimix", f"--config={cfg_file}", "--no_color"])
    messages = _capture_debug(monkeypatch)

    subcmd, _ = args_mod.set_arg()

    assert subcmd is None
    assert f"Config dir: {tmp_path.resolve()} (cli_cfg.json)" in messages
    assert "Provider model: cli-model" in messages
