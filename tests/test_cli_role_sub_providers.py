"""Tests for ``--sub_agent`` / ``--planner`` / ``--researcher`` CLI config flags.

Each flag points at a standalone JSON config file and follows the
``{"role": <role>, "json": <path>}`` sub-provider design in
``kimix.utils.config``: root-level provider fields only (non-recursive),
``role`` forced to the flag's role, missing keys inherited from the main
provider, and path lookup identical to ``--config``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest

import kimix.base as base
import kimix.ui.printing as printing
import kimix.utils._globals as _globals
import kimix.utils.config as config_mod
from kimix.cli_impl import args as args_mod
from kimix.cli_impl import gui_cmd


def _write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(data))
    return path


def _provider(model: str, role: str | None = None, **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "model": model,
        "max_context_size": 100000,
        "url": f"https://api.example.com/{model}",
        "type": "openai_legacy",
        "api_key": f"sk-{model}",
    }
    if role is not None:
        entry["role"] = role
    entry.update(overrides)
    return entry


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(base, "_default_provider", None)
    monkeypatch.setattr(base, "_default_sub_providers", [])
    monkeypatch.setattr(base, "_default_skill_dirs", [])
    monkeypatch.setattr(_globals, "_default_session", None)
    config_mod.clear_config_json_cache()
    yield
    config_mod.clear_config_json_cache()


@pytest.fixture
def warnings(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    captured: list[str] = []
    monkeypatch.setattr(printing, "print_warning", captured.append)
    return captured


# ---------------------------------------------------------------------------
# kimix.utils.config.init(role=...)
# ---------------------------------------------------------------------------


class TestConfigInitRoleOverrides:
    def test_registers_all_three_roles(self, tmp_path: Path) -> None:
        main = _write_json(tmp_path / "main.json", _provider("main-model"))
        sub = _write_json(tmp_path / "sub.json", _provider("sub-model"))
        plan = _write_json(tmp_path / "plan.json", _provider("plan-model"))
        research = _write_json(tmp_path / "research.json", _provider("research-model"))

        config_mod.init(
            config_path=main,
            sub_agent=sub,
            planner=plan,
            researcher=research,
            colorful_print=False,
        )

        assert base._default_provider["model"] == "main-model"
        assert base.get_default_sub_provider("sub_agent")["model"] == "sub-model"
        assert base.get_default_sub_provider("planner")["model"] == "plan-model"
        assert base.get_default_sub_provider("researcher")["model"] == "research-model"
        assert base.get_default_sub_provider("planner")["role"] == "planner"

    def test_missing_fields_inherited_from_main_provider(self, tmp_path: Path) -> None:
        main = _write_json(
            tmp_path / "main.json",
            _provider("main-model", temperature=0.3, max_tokens=4096),
        )
        # Role file only names the model; type/url/api_key/context size come from main.
        plan = _write_json(tmp_path / "plan.json", {"model": "cheap-plan"})

        config_mod.init(config_path=main, planner=plan, colorful_print=False)

        entry = base.get_default_sub_provider("planner")
        assert entry["model"] == "cheap-plan"
        assert entry["type"] == "openai_legacy"
        assert entry["url"] == "https://api.example.com/main-model"
        assert entry["api_key"] == "sk-main-model"
        assert entry["max_context_size"] == 100000
        assert entry["temperature"] == 0.3
        assert entry["max_tokens"] == 4096

    def test_cross_type_skips_auth_specific_inheritance(self, tmp_path: Path) -> None:
        main = _write_json(
            tmp_path / "main.json",
            _provider(
                "main-model",
                oauth={"client_id": "cid"},
                openai_settings={"reasoning_effort": "high"},
            ),
        )
        other_type = _write_json(
            tmp_path / "anthropic.json",
            _provider("claude", type="anthropic", url="https://api.anthropic.com"),
        )
        same_type = _write_json(tmp_path / "same.json", {"model": "same-type"})

        config_mod.init(
            config_path=main,
            planner=other_type,
            researcher=same_type,
            colorful_print=False,
        )

        planner = base.get_default_sub_provider("planner")
        assert "oauth" not in planner
        assert "openai_settings" not in planner

        researcher = base.get_default_sub_provider("researcher")
        assert researcher["oauth"] == {"client_id": "cid"}
        assert researcher["openai_settings"] == {"reasoning_effort": "high"}

    def test_cli_overrides_same_role_and_preserves_others(self, tmp_path: Path) -> None:
        main = _write_json(
            tmp_path / "main.json",
            {
                **_provider("main-model"),
                "sub_providers": [
                    _provider("old-sub", role="sub_agent"),
                    _provider("old-plan", role="planner"),
                    _provider("backup-1", role="backup"),
                    _provider("backup-2", role="backup"),
                ],
            },
        )
        plan = _write_json(tmp_path / "plan.json", _provider("cli-plan"))

        config_mod.init(config_path=main, planner=plan, colorful_print=False)

        assert base.get_default_sub_provider("planner")["model"] == "cli-plan"
        assert len(base.get_default_sub_providers_by_role("planner")) == 1
        assert base.get_default_sub_provider("sub_agent")["model"] == "old-sub"
        assert len(base.get_default_sub_providers_by_role("backup")) == 2

    @pytest.mark.parametrize("role", ["sub_agent", "planner", "researcher"])
    def test_cli_overrides_singular_sub_provider_dict(
        self, tmp_path: Path, role: str
    ) -> None:
        main = _write_json(
            tmp_path / "main.json",
            {
                **_provider("main-model"),
                "sub_provider": _provider(f"cfg-{role}", role=role),
            },
        )
        cli_file = _write_json(tmp_path / f"{role}.json", _provider(f"cli-{role}"))

        config_mod.init(
            config_path=main, colorful_print=False, **{role: cli_file}
        )

        assert base.get_default_sub_provider(role)["model"] == f"cli-{role}"
        assert base.get_default_sub_providers_by_role(role) == [
            base.get_default_sub_provider(role)
        ]
        assert base._default_sub_providers[0]["role"] == role

    def test_cli_overrides_singular_sub_provider_json_link(self, tmp_path: Path) -> None:
        _write_json(tmp_path / "cfg_sub.json", _provider("linked-cfg-sub"))
        main = _write_json(
            tmp_path / "main.json",
            {
                **_provider("main-model"),
                "sub_provider": {"role": "sub_agent", "json": "cfg_sub.json"},
            },
        )
        cli_sub = _write_json(tmp_path / "cli_sub.json", _provider("cli-sub"))

        config_mod.init(config_path=main, sub_agent=cli_sub, colorful_print=False)

        assert base.get_default_sub_provider("sub_agent")["model"] == "cli-sub"
        assert len(base.get_default_sub_providers_by_role("sub_agent")) == 1

    def test_cli_overrides_roleless_singular_sub_provider(self, tmp_path: Path) -> None:
        # A singular `sub_provider` without `role` defaults to `sub_agent`.
        main = _write_json(
            tmp_path / "main.json",
            {**_provider("main-model"), "sub_provider": _provider("roleless-cfg-sub")},
        )
        cli_sub = _write_json(tmp_path / "cli_sub.json", _provider("cli-sub"))

        config_mod.init(config_path=main, sub_agent=cli_sub, colorful_print=False)

        assert base.get_default_sub_provider("sub_agent")["model"] == "cli-sub"
        assert len(base.get_default_sub_providers_by_role("sub_agent")) == 1

    def test_reinit_without_sub_providers_does_not_leak_previous_roles(
        self, tmp_path: Path
    ) -> None:
        first = _write_json(
            tmp_path / "first.json",
            {
                **_provider("first-model"),
                "sub_provider": _provider("first-plan", role="planner"),
            },
        )
        second = _write_json(tmp_path / "second.json", _provider("second-model"))
        cli_plan = _write_json(tmp_path / "cli_plan.json", _provider("cli-plan"))

        config_mod.init(config_path=first, colorful_print=False)
        assert base.get_default_sub_provider("planner")["model"] == "first-plan"

        config_mod.init(config_path=second, planner=cli_plan, colorful_print=False)

        assert [p["model"] for p in base._default_sub_providers] == ["cli-plan"]

    def test_nested_sub_providers_in_role_file_ignored(self, tmp_path: Path) -> None:
        main = _write_json(tmp_path / "main.json", _provider("main-model"))
        plan = _write_json(
            tmp_path / "plan.json",
            {
                **_provider("plan-model"),
                "sub_providers": [_provider("nested-research", role="researcher")],
                "json": "other.json",
            },
        )

        config_mod.init(config_path=main, planner=plan, colorful_print=False)

        assert base.get_default_sub_provider("planner")["model"] == "plan-model"
        assert base.get_default_sub_provider("researcher") is None
        assert "json" not in base.get_default_sub_provider("planner")
        assert "sub_providers" not in base.get_default_sub_provider("planner")

    def test_role_key_in_file_is_overridden_by_flag(self, tmp_path: Path) -> None:
        main = _write_json(tmp_path / "main.json", _provider("main-model"))
        plan = _write_json(tmp_path / "plan.json", _provider("plan-model", role="other"))

        config_mod.init(config_path=main, planner=plan, colorful_print=False)

        assert base.get_default_sub_provider("planner")["model"] == "plan-model"
        assert base.get_default_sub_provider("other") is None

    def test_relative_path_searched_upward_from_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_json(tmp_path / "plan.json", _provider("plan-model"))
        nested = tmp_path / "a" / "b"
        nested.mkdir(parents=True)
        monkeypatch.chdir(nested)

        config_mod.init(planner="plan.json", colorful_print=False)

        assert base.get_default_sub_provider("planner")["model"] == "plan-model"

    def test_missing_role_file_exits(self, tmp_path: Path) -> None:
        main = _write_json(tmp_path / "main.json", _provider("main-model"))

        with pytest.raises(SystemExit) as exc:
            config_mod.init(config_path=main, sub_agent="missing.json", colorful_print=False)
        assert exc.value.code == 1

    def test_invalid_role_provider_warns_and_keeps_config_entry(
        self, tmp_path: Path, warnings: list[str]
    ) -> None:
        main = _write_json(
            tmp_path / "main.json",
            {
                **_provider("main-model"),
                "sub_providers": [_provider("cfg-plan", role="planner")],
            },
        )
        # Inheriting from main fills type/url/max_context_size, but never `model`.
        bad = _write_json(tmp_path / "bad.json", {"url": "https://other.example.com"})

        config_mod.init(config_path=main, planner=bad, colorful_print=False)

        assert base.get_default_sub_provider("planner")["model"] == "cfg-plan"
        assert any("missing keys" in w and "model" in w for w in warnings)

    def test_sub_provider_differs_and_create_config(self, tmp_path: Path) -> None:
        main = _write_json(tmp_path / "main.json", _provider("main-model"))
        same = _write_json(
            tmp_path / "same.json",
            _provider("main-model", url="https://api.example.com/main-model"),
        )
        cheaper = _write_json(tmp_path / "cheap.json", _provider("cheap-model"))

        config_mod.init(config_path=main, planner=same, researcher=cheaper, colorful_print=False)

        assert config_mod.sub_provider_differs("planner") is False
        assert config_mod.sub_provider_differs("researcher") is True

        cfg, provider_dict = config_mod._create_config(
            dict(base.get_default_sub_provider("researcher"))
        )
        assert provider_dict["role"] == "researcher"
        assert cfg.model.model == "cheap-model"
        assert cfg.provider.api_key.get_secret_value() == "sk-cheap-model"


# ---------------------------------------------------------------------------
# CLI argument parsing (kimix.cli_impl.args.set_arg)
# ---------------------------------------------------------------------------


class TestCliRoleArguments:
    def test_equals_form_end_to_end(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_json(tmp_path / "main.json", _provider("main-model"))
        _write_json(tmp_path / "sub.json", _provider("sub-model"))
        _write_json(tmp_path / "plan.json", _provider("plan-model"))
        _write_json(tmp_path / "res.json", _provider("res-model"))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "kimix",
                "--config=main.json",
                "--sub_agent=sub.json",
                "--planner=plan.json",
                "--researcher=res.json",
                "--no_color",
            ],
        )

        subcmd, args = args_mod.set_arg()

        assert subcmd is None
        assert args.config == "main.json"
        assert args.sub_agent == "sub.json"
        assert args.planner == "plan.json"
        assert args.researcher == "res.json"
        assert base.get_default_sub_provider("sub_agent")["model"] == "sub-model"
        assert base.get_default_sub_provider("planner")["model"] == "plan-model"
        assert base.get_default_sub_provider("researcher")["model"] == "res-model"

    def test_cli_flags_beat_singular_sub_provider_in_config_json(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_json(
            tmp_path / "main.json",
            {
                **_provider("main-model"),
                "sub_provider": {
                    "model": "cfg-sub",
                    "max_context_size": 100000,
                    "url": "https://cfg.example.com",
                    "type": "openai_legacy",
                },
            },
        )
        _write_json(tmp_path / "cli_sub.json", {"model": "cli-sub"})
        monkeypatch.setattr(
            sys,
            "argv",
            ["kimix", "--config=main.json", "--sub_agent=cli_sub.json", "--no_color"],
        )

        args_mod.set_arg()

        entry = base.get_default_sub_provider("sub_agent")
        assert entry["model"] == "cli-sub"
        # Inherited from main config, not from the overridden `sub_provider`.
        assert entry["url"] == "https://api.example.com/main-model"
        assert len(base.get_default_sub_providers_by_role("sub_agent")) == 1

    def test_space_separated_form(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_json(tmp_path / "sub.json", _provider("sub-model"))
        _write_json(tmp_path / "plan.json", _provider("plan-model"))
        monkeypatch.setattr(
            sys,
            "argv",
            ["kimix", "serve", "--sub_agent", "sub.json", "--planner", "plan.json", "--no_color"],
        )

        subcmd, args = args_mod.set_arg()

        assert subcmd == "serve"
        assert args.sub_agent == "sub.json"
        assert args.planner == "plan.json"
        assert args.researcher is None
        assert base.get_default_sub_provider("sub_agent")["model"] == "sub-model"
        assert base.get_default_sub_provider("planner")["model"] == "plan-model"

    def test_flags_before_and_after_subcommand(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write_json(tmp_path / "sub.json", _provider("sub-model"))
        _write_json(tmp_path / "plan.json", _provider("plan-model"))
        _write_json(tmp_path / "res.json", _provider("res-model"))
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "kimix",
                "--sub_agent=sub.json",
                "serve",
                "--planner",
                "plan.json",
                "--researcher=res.json",
                "--no_color",
            ],
        )

        subcmd, args = args_mod.set_arg()

        assert subcmd == "serve"
        assert args.sub_agent == "sub.json"
        assert args.planner == "plan.json"
        assert args.researcher == "res.json"
        assert base.get_default_sub_provider("sub_agent")["model"] == "sub-model"
        assert base.get_default_sub_provider("planner")["model"] == "plan-model"
        assert base.get_default_sub_provider("researcher")["model"] == "res-model"

    def test_sub_agent_hyphen_alias(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _write_json(tmp_path / "sub.json", _provider("sub-model"))
        monkeypatch.setattr(sys, "argv", ["kimix", "--sub-agent=sub.json", "--no_color"])

        _, args = args_mod.set_arg()

        assert args.sub_agent == "sub.json"
        assert base.get_default_sub_provider("sub_agent")["model"] == "sub-model"

    def test_role_flag_not_treated_as_config_shorthand(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Even if a file literally named ``planner=plan.json`` exists in CWD,
        # ``--planner=plan.json`` must not be picked up by the `--*.json` shorthand.
        _write_json(tmp_path / "planner=plan.json", _provider("decoy"))
        _write_json(tmp_path / "plan.json", _provider("plan-model"))
        captured: dict[str, Any] = {}

        def fake_init(**kwargs: Any) -> None:
            captured.update(kwargs)

        monkeypatch.setattr(config_mod, "init", fake_init)
        monkeypatch.setattr(
            sys, "argv", ["kimix", "serve", "--planner=plan.json", "--no_color"]
        )

        args_mod.set_arg()

        assert captured["config_path"] is None
        assert captured["planner"] == "plan.json"

    def test_connect_skips_role_config_loading(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            sys, "argv", ["kimix", "--connect", "--planner=must-not-be-loaded.json"]
        )
        monkeypatch.setattr(
            config_mod, "init", lambda **_: pytest.fail("connect loaded role config")
        )

        subcmd, _ = args_mod.set_arg()

        assert subcmd == "connect"

    def test_default_config_init_forwards_role_flags(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[dict[str, Any]] = []
        monkeypatch.setattr(config_mod, "init", lambda **kw: calls.append(kw))
        monkeypatch.setattr(base, "_default_provider", None)
        monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
        # Point the default_config.json lookup at an isolated package dir.
        fake_cli_impl = tmp_path / "pkg" / "cli_impl"
        fake_cli_impl.mkdir(parents=True)
        monkeypatch.setattr(args_mod, "__file__", str(fake_cli_impl / "args.py"))

        ns = SimpleNamespace(
            config=None,
            no_yolo=False,
            no_think=False,
            skill_dir=None,
            manually_cot=False,
            no_color=True,
            clean=False,
            sub_agent="sub.json",
            planner="plan.json",
            researcher="res.json",
        )
        args_mod._maybe_run_default_config_init(ns)

        assert len(calls) == 1
        assert calls[0]["sub_agent"] == "sub.json"
        assert calls[0]["planner"] == "plan.json"
        assert calls[0]["researcher"] == "res.json"


# ---------------------------------------------------------------------------
# GUI backend forwarding (kimix.cli_impl.gui_cmd.run_gui)
# ---------------------------------------------------------------------------


def test_gui_forwards_role_flags_to_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spawned: list[list[str]] = []

    class _StopWait:
        def poll(self) -> None:
            return None

        def wait(self, timeout: float | None = None) -> None:
            raise KeyboardInterrupt

        def terminate(self) -> None:
            pass

    monkeypatch.setattr(gui_cmd, "_resolve_uv", lambda: "uv")
    monkeypatch.setattr(gui_cmd, "_find_available_port", lambda host, port: port)
    monkeypatch.setattr(
        gui_cmd.subprocess, "Popen", lambda cmd, **kw: (spawned.append(cmd), _StopWait())[1]
    )
    monkeypatch.setattr(gui_cmd.time, "sleep", lambda _: None)
    monkeypatch.setattr(gui_cmd.signal, "signal", lambda *_: None)

    ns = SimpleNamespace(
        host="127.0.0.1",
        port=4096,
        fe_port=5173,
        build=False,
        no_fe=True,
        config="main.json",
        sub_agent="sub.json",
        planner="plan.json",
        researcher="res.json",
    )
    try:
        gui_cmd.run_gui(ns)
    except KeyboardInterrupt:
        pass

    assert spawned, "backend was not spawned"
    be_cmd = spawned[0]
    assert "--config=main.json" in be_cmd
    assert "--sub_agent=sub.json" in be_cmd
    assert "--planner=plan.json" in be_cmd
    assert "--researcher=res.json" in be_cmd
