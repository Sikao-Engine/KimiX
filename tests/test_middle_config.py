from __future__ import annotations

import json
from pathlib import Path

import orjson
import pytest

from kimix.middle.config import MiddleConfigError, load_middle_config
from middle_helpers import make_middle_config, make_provider, write_middle_config


def _write_raw(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "middle.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_basic_normalization_and_defaults(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {
            "first_model": make_provider("first_model"),
            "second_model": make_provider(
                "second_model",
                base_url="https://second.test/v1",
                weight=2,
                capabilities=["thinking", "image_in"],
                thinking_effort="high",
                reasoning_key="reasoning",
                reasoning_echo="always",
                token_field="max_completion_tokens",
                headers={"x-custom": "1"},
                fallback=True,
                support_params=["stream_options"],
                deny_params=["logit_bias"],
                prompt_cache_key=True,
                thinking_style="toggle",
                thinking_field="enable_thinking",
                thinking_split=True,
                system_only_start=True,
            ),
        },
    )
    cfg = load_middle_config(path)
    assert list(cfg.providers) == ["first_model", "second_model"]
    assert cfg.aliases == ["first_model", "second_model"]
    assert cfg.ring_order == ["first_model", "second_model", "second_model"]
    assert cfg.settings.host == "127.0.0.1"
    assert cfg.settings.port == 4098
    p = cfg.providers["first_model"]
    assert p.type == "openai_legacy"
    assert p.api_key == "sk-first_model-0123456789"
    assert p.max_tokens == 32000  # max_context_size // 4
    assert p.fallback is False
    assert p.thinking_field is None
    p2 = cfg.providers["second_model"]
    assert p2.url == "https://second.test/v1"
    assert p2.capabilities == ["thinking", "image_in"]
    assert p2.headers == {"x-custom": "1"}
    assert p2.deny_params == ["logit_bias"]
    assert p2.support_params == ["stream_options"]
    assert p2.weight == 2


def test_missing_model_and_url_name_alias(tmp_path: Path) -> None:
    path = write_middle_config(tmp_path, {"bad_alias": {"api_key": "x"}})
    with pytest.raises(MiddleConfigError) as excinfo:
        load_middle_config(path)
    text = str(excinfo.value)
    assert "bad_alias" in text
    assert "model" in text
    assert "url" in text


def test_non_openai_legacy_type_rejected(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path, {"p": make_provider("p", type="anthropic")}
    )
    with pytest.raises(MiddleConfigError, match="v1 only supports openai_legacy"):
        load_middle_config(path)


def test_reserved_and_invalid_aliases(tmp_path: Path) -> None:
    path = write_middle_config(tmp_path, {"auto": make_provider("auto")})
    with pytest.raises(MiddleConfigError, match="reserved"):
        load_middle_config(path)

    path = write_middle_config(tmp_path, {"_hidden": make_provider("_hidden")})
    with pytest.raises(MiddleConfigError, match="reserved for middle internals"):
        load_middle_config(path)

    path = write_middle_config(tmp_path, {"first": {"foo": 1}})
    with pytest.raises(MiddleConfigError, match="provider 'first'"):
        load_middle_config(path)


def test_single_provider_root_rejected(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {"model": "x", "url": "https://x", "api_key": "k"},
    )
    with pytest.raises(MiddleConfigError, match="single provider config"):
        load_middle_config(path)


def test_empty_provider_map_rejected(tmp_path: Path) -> None:
    path = write_middle_config(tmp_path, {"_middle": {"port": 4098}})
    with pytest.raises(MiddleConfigError, match="at least one provider"):
        load_middle_config(path)


def test_invalid_json_and_non_object_root(tmp_path: Path) -> None:
    path = _write_raw(tmp_path, "{ not json }")
    with pytest.raises(MiddleConfigError, match="invalid JSON"):
        load_middle_config(path)
    path = _write_raw(tmp_path, "[1, 2]")
    with pytest.raises(MiddleConfigError, match="root must be a JSON object"):
        load_middle_config(path)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(MiddleConfigError, match="config file not found"):
        load_middle_config(tmp_path / "nope.json")


def test_duplicate_alias_warning_last_wins(tmp_path: Path) -> None:
    first = orjson.dumps(make_provider("p", model="m1")).decode()
    second = orjson.dumps(make_provider("p", model="m2")).decode()
    path = _write_raw(tmp_path, '{"p": %s, "p": %s}' % (first, second))
    cfg = load_middle_config(path)
    assert cfg.providers["p"].model == "m2"
    assert any("duplicate key 'p' in middle config" in w for w in cfg.warnings)


def test_api_key_array_rejected_with_split_example(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path, {"first": make_provider("first", api_key=["sk-a", "sk-b"])}
    )
    with pytest.raises(MiddleConfigError) as excinfo:
        load_middle_config(path)
    text = str(excinfo.value)
    assert "api_key must be a single string" in text
    assert '{"first_a":' in text and '"first_b":' in text


def test_loopback_empty_key_uses_local_placeholder(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {
            "local_model": make_provider(
                "local_model", url="http://127.0.0.1:8000/v1", api_key=""
            )
        },
    )
    cfg = load_middle_config(path)
    assert cfg.providers["local_model"].api_key == "local"
    assert any("placeholder" in w for w in cfg.warnings)


def test_non_loopback_empty_key_is_error(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path, {"remote": make_provider("remote", api_key="")}
    )
    with pytest.raises(MiddleConfigError, match="api_key is required for non-loopback"):
        load_middle_config(path)


def test_max_context_size_inference_and_default_fallback(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {
            "known": make_provider(
                "known", model="deepseek-v4-flash", max_context_size=None, max_tokens=None
            ),
            "unknown": make_provider(
                "unknown",
                model="totally-unknown-model-xyz",
                max_context_size=None,
                max_tokens=None,
            ),
        },
    )
    cfg = load_middle_config(path)
    known = cfg.providers["known"]
    assert known.max_context_size == 1_000_000
    assert known.max_tokens == 384_000
    unknown = cfg.providers["unknown"]
    assert unknown.max_context_size == 128000
    assert unknown.max_tokens == 32000
    assert any(
        "cannot infer max_context_size" in w and "unknown" in w for w in cfg.warnings
    )

    path2 = write_middle_config(
        tmp_path,
        {
            "unknown": make_provider(
                "unknown",
                model="totally-unknown-model-xyz",
                max_context_size=None,
                max_tokens=None,
            )
        }
        | {"_middle": {"default_context_size": 64000}},
    )
    cfg2 = load_middle_config(path2)
    assert cfg2.providers["unknown"].max_context_size == 64000
    assert cfg2.providers["unknown"].max_tokens == 16000


def test_services_ignored_with_single_warning(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {"first": make_provider("first", services={"search": {}})},
    )
    cfg = load_middle_config(path)
    matches = [w for w in cfg.warnings if "'services' is ignored" in w]
    assert len(matches) == 1


def test_port_and_settings_validation(tmp_path: Path) -> None:
    for bad_port in (0, 65536, "4098", True, 4098.5):
        path = write_middle_config(
            tmp_path,
            {"p": make_provider("p")} | {"_middle": {"port": bad_port}},
        )
        with pytest.raises(MiddleConfigError, match="1..65535"):
            load_middle_config(path)

    for bad_settings in (
        {"host": ""},
        {"ring": "random"},
        {"pin_max_entries": 0},
        {"default_context_size": 0},
        {"state_flush_ms": -1},
        {"max_request_bytes": 0},
        {"cooldown_base_s": -1},
    ):
        path = write_middle_config(
            tmp_path, {"p": make_provider("p")} | {"_middle": bad_settings}
        )
        with pytest.raises(MiddleConfigError):
            load_middle_config(path)


def test_provider_field_validation(tmp_path: Path) -> None:
    bad_overrides = [
        {"reasoning_echo": "sometimes"},
        {"token_field": "max_output_tokens"},
        {"thinking_style": "magic"},
        {"headers": ["a"]},
        {"support_params": "tools"},
        {"deny_params": [1]},
        {"weight": 0},
        {"max_context_size": -1},
        {"max_tokens": -5},
        {"capabilities": "thinking"},
        {"services": {"search": {}}},  # service is allowed; excluded below
    ]
    for overrides in bad_overrides:
        if "services" in overrides:
            continue
        path = write_middle_config(
            tmp_path, {"p": make_provider("p", **overrides)}
        )
        with pytest.raises(MiddleConfigError):
            load_middle_config(path)


def test_unknown_keys_and_auto_rotate_entries_warn(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {
            "p": make_provider("p", mystery_key=1),
            "_middle": {
                "unknown_setting": 1,
                "auto_rotate_on": ["auth", "bogus_kind"],
            },
        },
    )
    cfg = load_middle_config(path)
    assert any("unknown key 'mystery_key'" in w for w in cfg.warnings)
    assert any("unknown _middle setting 'unknown_setting'" in w for w in cfg.warnings)
    assert any("bogus_kind" in w for w in cfg.warnings)
    assert cfg.settings.auto_rotate_on == ["auth"]


def test_host_port_precedence(tmp_path: Path) -> None:
    _, cfg = make_middle_config(tmp_path, {"p": make_provider("p")})
    assert cfg.resolve_listen(None, None) == ("127.0.0.1", 4098)
    assert cfg.resolve_listen("0.0.0.0", 5000) == ("0.0.0.0", 5000)

    _, cfg2 = make_middle_config(
        tmp_path, {"p": make_provider("p")}, host="localhost", port=4100
    )
    assert cfg2.resolve_listen(None, None) == ("localhost", 4100)
    assert cfg2.resolve_listen("127.0.0.2", None) == ("127.0.0.2", 4100)
    assert cfg2.resolve_listen(None, 4200) == ("localhost", 4200)
    assert cfg2.resolve_listen("0.0.0.0", 4201) == ("0.0.0.0", 4201)


def test_config_hash_stability_and_masking(tmp_path: Path) -> None:
    data = {"p": make_provider("p", api_key="sk-supersecret-0123456789")}
    path1 = write_middle_config(tmp_path, data)
    cfg1 = load_middle_config(path1)
    cfg1b = load_middle_config(path1)
    assert cfg1.config_hash == cfg1b.config_hash
    assert len(cfg1.config_hash) == 16
    assert "sk-supersecret" not in cfg1.config_hash
    assert "sk-supersecret" not in orjson.dumps(cfg1.models_payload()).decode()

    # Changing provider order changes the hash.
    path2 = write_middle_config(
        tmp_path,
        {
            "p": make_provider("p", api_key="sk-supersecret-0123456789"),
            "q": make_provider("q"),
        },
    )
    cfg2 = load_middle_config(path2)
    path3 = write_middle_config(
        tmp_path,
        {
            "q": make_provider("q"),
            "p": make_provider("p", api_key="sk-supersecret-0123456789"),
        },
    )
    cfg3 = load_middle_config(path3)
    assert cfg2.config_hash != cfg3.config_hash
    assert cfg2.config_hash != cfg1.config_hash

    # Swapping the raw key changes masked_key and therefore the hash.
    path4 = write_middle_config(
        tmp_path, {"p": make_provider("p", api_key="sk-othersecret-9876543210")}
    )
    cfg4 = load_middle_config(path4)
    assert cfg4.config_hash != cfg1.config_hash


def test_models_payload_auto_takes_min(tmp_path: Path) -> None:
    _, cfg = make_middle_config(
        tmp_path,
        {
            "first_model": make_provider(
                "first_model", max_context_size=200000, max_tokens=50000
            ),
            "second_model": make_provider(
                "second_model", max_context_size=100000, max_tokens=20000
            ),
        },
    )
    payload = cfg.models_payload()
    assert payload["object"] == "list"
    assert payload["x_kimix_middle"]["default_stream"] is True
    assert payload["x_kimix_middle"]["config_hash"] == cfg.config_hash
    by_id = {entry["id"]: entry for entry in payload["data"]}
    assert list(by_id) == ["auto", "first_model", "second_model"]
    assert by_id["auto"]["context_length"] == 100000
    assert by_id["auto"]["max_output_tokens"] == 20000
    assert by_id["first_model"]["context_length"] == 200000
    assert by_id["first_model"]["max_output_tokens"] == 50000
    assert by_id["second_model"]["max_output_tokens"] == 20000
    for entry in payload["data"]:
        assert entry["object"] == "model"
        assert entry["owned_by"] == "kimix-middle"
        assert isinstance(entry["created"], int)


def test_warnings_out_parameter(tmp_path: Path) -> None:
    path = write_middle_config(
        tmp_path,
        {"p": make_provider("p", services={"search": {}})},
    )
    out: list[str] = []
    cfg = load_middle_config(path, warnings=out)
    assert out == cfg.warnings
