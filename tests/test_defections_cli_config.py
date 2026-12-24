"""Tests for CLI/env overrides: non-interactive mode, thinking effort, adaptive reasoning."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

import kimix.base as base
import kimix.utils.config as config_mod
from kimix.cli_impl import args as args_mod


def _provider(model: str = "m") -> dict[str, Any]:
    return {
        "model": model,
        "max_context_size": 100000,
        "url": f"https://api.example.com/{model}",
        "type": "openai_legacy",
        "api_key": f"sk-{model}",
    }


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(base, "_default_provider", None)
    monkeypatch.setattr(base, "_default_non_interactive", None)
    monkeypatch.setattr(base, "_default_thinking_effort", None)
    monkeypatch.setattr(base, "_default_adaptive_reasoning", None)
    monkeypatch.delenv("KIMIX_NON_INTERACTIVE", raising=False)
    monkeypatch.delenv("KIMIX_THINKING_EFFORT", raising=False)
    monkeypatch.delenv("KIMIX_ADAPTIVE_REASONING", raising=False)
    config_mod.clear_config_json_cache()
    yield
    config_mod.clear_config_json_cache()


class _FakeTTY:
    def __init__(self, tty: bool) -> None:
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class TestCliFlags:
    def test_explicit_non_interactive_and_reasoning_flags(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "kimix",
                "--thinking-effort",
                "low",
                "--adaptive-reasoning",
                "--non-interactive",
                "--no_color",
            ],
        )
        monkeypatch.setattr(config_mod, "init", lambda **_kwargs: None)
        monkeypatch.setattr(sys, "stdin", _FakeTTY(True))
        _subcmd, args = args_mod.set_arg()
        assert args.thinking_effort == "low"
        assert args.adaptive_reasoning is True
        assert args.non_interactive is True
        assert base._default_non_interactive is True
        assert base._default_thinking_effort == "low"
        assert base._default_adaptive_reasoning is True

    def test_piped_stdin_sets_non_interactive_default(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["kimix", "--no_color"])
        monkeypatch.setattr(config_mod, "init", lambda **_kwargs: None)
        monkeypatch.setattr(sys, "stdin", _FakeTTY(False))
        args_mod.set_arg()
        assert base._default_non_interactive is True

    def test_interactive_flag_overrides_piped_stdin(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "argv", ["kimix", "--interactive", "--no_color"])
        monkeypatch.setattr(config_mod, "init", lambda **_kwargs: None)
        monkeypatch.setattr(sys, "stdin", _FakeTTY(False))
        args_mod.set_arg()
        assert base._default_non_interactive is False

    def test_env_non_interactive_used_when_no_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("KIMIX_NON_INTERACTIVE", "1")
        monkeypatch.setattr(sys, "argv", ["kimix", "--no_color"])
        monkeypatch.setattr(config_mod, "init", lambda **_kwargs: None)
        monkeypatch.setattr(sys, "stdin", _FakeTTY(True))
        args_mod.set_arg()
        assert base._default_non_interactive is True

    def test_new_flags_are_registered(self) -> None:
        src = Path(args_mod.__file__).read_text(encoding="utf-8")
        for flag in (
            "--thinking-effort",
            "--adaptive-reasoning",
            "--non-interactive",
            "--interactive",
        ):
            assert flag in src


class TestCreateConfigOverrides:
    def test_cli_thinking_effort_and_adaptive_and_non_interactive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(base, "_default_thinking_effort", "low")
        monkeypatch.setattr(base, "_default_adaptive_reasoning", True)
        monkeypatch.setattr(base, "_default_non_interactive", True)
        cfg, _ = config_mod._create_config(_provider())
        assert cfg.thinking_effort == "low"
        assert cfg.loop_control.adaptive_reasoning_enabled is True
        assert cfg.loop_control.non_interactive is True

    def test_env_overrides_applied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("KIMIX_THINKING_EFFORT", "low")
        monkeypatch.setenv("KIMIX_ADAPTIVE_REASONING", "1")
        monkeypatch.setenv("KIMIX_NON_INTERACTIVE", "1")
        cfg, _ = config_mod._create_config(_provider())
        assert cfg.thinking_effort == "low"
        assert cfg.loop_control.adaptive_reasoning_enabled is True
        assert cfg.loop_control.non_interactive is True

    def test_cli_thinking_effort_beats_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("KIMIX_THINKING_EFFORT", "max")
        monkeypatch.setattr(base, "_default_thinking_effort", "medium")
        cfg, _ = config_mod._create_config(_provider())
        assert cfg.thinking_effort == "medium"
        assert cfg.default_thinking is True

    def test_cli_thinking_effort_off_disables_default_thinking(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = _provider()
        provider["thinking_effort"] = "high"
        monkeypatch.setattr(base, "_default_thinking_effort", "off")
        cfg, _ = config_mod._create_config(provider)
        assert cfg.thinking_effort == "off"
        assert cfg.default_thinking is False

    def test_default_config_thinking_effort_not_max(self) -> None:
        import orjson

        data = orjson.loads(
            (Path(config_mod.__file__).parent.parent / "default_config.json").read_bytes()
        )
        assert data.get("thinking_effort") != "max"
