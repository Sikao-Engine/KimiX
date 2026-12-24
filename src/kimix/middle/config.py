"""Middle-end configuration loading, validation and normalization."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import orjson
import xxhash

from .errors import mask_key

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 4098
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_ROTATE_KINDS = ("auth", "quota", "rate_limit", "server", "network", "timeout")

_PROVIDER_KNOWN_KEYS = frozenset(
    {
        "type",
        "model",
        "url",
        "base_url",
        "api_key",
        "max_context_size",
        "max_tokens",
        "capabilities",
        "thinking_effort",
        "reasoning_key",
        "reasoning_echo",
        "token_field",
        "headers",
        "fallback",
        "support_params",
        "deny_params",
        "weight",
        "prompt_cache_key",
        "thinking_style",
        "thinking_field",
        "thinking_split",
        "system_only_start",
        "disabled",
        "services",
    }
)


class MiddleConfigError(Exception):
    """Raised when a middle configuration is invalid.

    ``args[0]`` may contain one or more human-readable messages joined by
    newlines; ``messages`` exposes them individually.
    """

    def __init__(self, messages: str | list[str]) -> None:
        if isinstance(messages, str):
            items = [messages]
        else:
            items = list(messages)
        self.messages = items
        super().__init__("\n".join(items))


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    return host.strip().lower().strip("[]") in _LOOPBACK_HOSTS


def _url_host(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass
class ProviderConfig:
    alias: str = ""
    type: str = "openai_legacy"
    model: str = ""
    url: str = ""
    api_key: str = ""
    max_context_size: int = 128000
    max_tokens: int | None = None
    capabilities: list[str] = field(default_factory=list)
    thinking_effort: str | None = None
    reasoning_key: str = "reasoning_content"
    reasoning_echo: str = "auto"
    token_field: str = "auto"
    headers: dict[str, str] = field(default_factory=dict)
    fallback: bool = False
    support_params: list[str] | None = None
    deny_params: list[str] = field(default_factory=list)
    weight: int = 1
    prompt_cache_key: bool = False
    thinking_style: str | None = None
    thinking_field: str | None = None
    thinking_split: bool = False
    system_only_start: bool = False
    disabled: bool = False

    @property
    def masked_key(self) -> str:
        return mask_key(self.api_key)


@dataclass
class MiddleSettings:
    host: str = _DEFAULT_HOST
    port: int = _DEFAULT_PORT
    ring: str = "round_robin"
    session_pinning: bool = True
    pin_ttl_s: float = 3600
    cooldown_base_s: float = 30
    cooldown_max_s: float = 600
    first_byte_timeout_s: float = 180
    idle_timeout_s: float = 0
    persist_state: bool = True
    state_path: str = ".kimix_cache/middle_state.json"
    state_flush_ms: int = 1000
    pin_max_entries: int = 4096
    default_context_size: int = 128000
    auto_rotate_on: list[str] = field(default_factory=lambda: list(_ROTATE_KINDS))
    error_detail: bool = True
    passthrough_unknown: bool = False
    max_request_bytes: int = 64 * 1024 * 1024
    max_attempts: int | None = None
    connect_timeout_s: float = 10.0
    heartbeat_s: float = 15.0
    max_connections: int = 100
    max_keepalive_connections: int = 20
    # Analyze mode (traffic instrumentation for agent research).  Defaults off.
    analyze: bool = False
    analyze_output: str = ""
    analyze_format: str = "auto"
    analyze_max_requests: int = 200
    stream_log: bool = True
    stream_log_dir: str = ""


@dataclass
class MiddleConfig:
    providers: dict[str, ProviderConfig]
    settings: MiddleSettings
    config_hash: str = ""
    source_path: Path | None = None
    warnings: list[str] = field(default_factory=list)
    created_at: int = field(default_factory=lambda: int(time.time()))

    @property
    def aliases(self) -> list[str]:
        return list(self.providers)

    @property
    def ring_order(self) -> list[str]:
        order: list[str] = []
        for alias, provider in self.providers.items():
            order.extend([alias] * max(1, provider.weight))
        return order

    def resolve_listen(self, cli_host: str | None, cli_port: int | None) -> tuple[str, int]:
        host = cli_host if cli_host is not None else self.settings.host
        port = cli_port if cli_port is not None else self.settings.port
        if not isinstance(host, str) or not host.strip():
            raise MiddleConfigError("host must be a non-empty string")
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
            raise MiddleConfigError("_middle.port must be an integer in 1..65535")
        return host.strip(), port

    def models_payload(self) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []

        def model_entry(
            model_id: str, ctx: int, out: int, capabilities: list[str]
        ) -> dict[str, Any]:
            return {
                "id": model_id,
                "object": "model",
                "created": self.created_at,
                "owned_by": "kimix-middle",
                "context_length": ctx,
                "max_output_tokens": out,
                "capabilities": capabilities,
            }

        providers = list(self.providers.values())
        auto_context = min(p.max_context_size for p in providers)
        outputs = [p.max_tokens for p in providers if p.max_tokens is not None]
        auto_output = min(outputs) if outputs else auto_context // 4
        auto_capabilities = sorted(
            {cap for p in providers if not p.disabled for cap in p.capabilities}
        )
        entries.append(model_entry("auto", auto_context, auto_output, auto_capabilities))
        for alias, p in self.providers.items():
            entries.append(
                model_entry(
                    alias,
                    p.max_context_size,
                    p.max_tokens if p.max_tokens is not None else p.max_context_size // 4,
                    sorted(set(p.capabilities)),
                )
            )
        return {
            "object": "list",
            "data": entries,
            "x_kimix_middle": {
                "default_stream": True,
                "config_hash": self.config_hash,
            },
        }


def _detect_duplicate_keys(pairs: list[tuple[str, Any]], duplicates: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result and key not in duplicates:
            duplicates.append(key)
        result[key] = value
    return result


def _resolve_config_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        raise MiddleConfigError(f"config file not found: {path}")
    cwd_candidate = Path.cwd() / candidate
    if cwd_candidate.is_file():
        return cwd_candidate
    if candidate.is_file():
        return candidate
    raise MiddleConfigError(f"config file not found: {path}")


def _validate_provider(
    alias: str,
    raw: dict[str, Any],
    settings: MiddleSettings,
    warnings: list[str],
) -> ProviderConfig:
    errs: list[str] = []

    for key in raw:
        if key not in _PROVIDER_KNOWN_KEYS:
            warnings.append(f"provider '{alias}': unknown key '{key}' ignored")

    if "services" in raw:
        warnings.append(
            f"provider '{alias}': 'services' is ignored by kimix middle (model proxy only)"
        )

    provider_type = raw.get("type", "openai_legacy")
    if provider_type is None:
        provider_type = "openai_legacy"
    if not isinstance(provider_type, str) or provider_type != "openai_legacy":
        errs.append(
            f"provider '{alias}': unsupported type '{provider_type}'; "
            "v1 only supports openai_legacy"
        )

    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        errs.append(f"provider '{alias}': model is required and must be a non-empty string")

    url = raw.get("base_url") or raw.get("url")
    if not isinstance(url, str) or not url.strip():
        errs.append(f"provider '{alias}': url (or base_url) is required and must be a non-empty string")

    api_key_raw = raw.get("api_key")
    api_key = ""
    if isinstance(api_key_raw, (list, tuple)):
        errs.append(
            f"provider '{alias}': api_key must be a single string; split multiple accounts "
            f'into aliases, e.g. {{"{alias}_a": {{...}}, "{alias}_b": {{...}}}}'
        )
    elif api_key_raw is not None and not isinstance(api_key_raw, str):
        errs.append(f"provider '{alias}': api_key must be a string")
    elif isinstance(api_key_raw, str) and api_key_raw.strip():
        api_key = api_key_raw
    else:
        # missing / empty api_key
        host = _url_host(url) if isinstance(url, str) else None
        if isinstance(url, str) and url.strip() and _is_loopback_host(host):
            api_key = "local"
            warnings.append(
                f'provider \'{alias}\': empty api_key for loopback upstream; using placeholder "local"'
            )
        elif isinstance(url, str) and url.strip():
            errs.append(
                f"provider '{alias}': api_key is required for non-loopback upstream"
            )
        else:
            # invalid/missing url already reported; still report key problem only if non-loopback
            api_key = ""

    max_context_raw = raw.get("max_context_size")
    max_tokens_raw = raw.get("max_tokens")
    max_context_size: int | None = None
    max_tokens: int | None = None
    resolved_defaults: tuple[int, int | None] | None = None

    if max_context_raw is not None:
        if not _is_positive_int(max_context_raw):
            errs.append(
                f"provider '{alias}': max_context_size must be a positive integer"
            )
        else:
            max_context_size = max_context_raw
    else:
        if isinstance(model, str) and model.strip():
            try:
                from kimi_cli.config import _resolve_model_defaults  # type: ignore[import-not-found]

                resolved_defaults = _resolve_model_defaults(model)
            except Exception:
                resolved_defaults = None
        if resolved_defaults is not None:
            max_context_size = int(resolved_defaults[0])
            if max_tokens_raw is None and resolved_defaults[1] is not None:
                max_tokens = int(resolved_defaults[1])
        else:
            max_context_size = settings.default_context_size
            warnings.append(
                f"provider '{alias}': cannot infer max_context_size for model '{model}'; "
                f"using default {max_context_size}"
            )

    if max_tokens_raw is not None:
        if not _is_positive_int(max_tokens_raw):
            errs.append(f"provider '{alias}': max_tokens must be a positive integer")
        else:
            max_tokens = max_tokens_raw
    elif max_tokens is None and max_context_size is not None:
        max_tokens = max_context_size // 4

    capabilities_raw = raw.get("capabilities", [])
    capabilities: list[str] = []
    if capabilities_raw is None:
        capabilities = []
    elif isinstance(capabilities_raw, list) and all(isinstance(x, str) for x in capabilities_raw):
        capabilities = list(capabilities_raw)
    else:
        errs.append(f"provider '{alias}': capabilities must be a list of strings")

    thinking_effort = raw.get("thinking_effort")
    if thinking_effort is not None and not isinstance(thinking_effort, str):
        errs.append(f"provider '{alias}': thinking_effort must be a string or null")

    reasoning_key = raw.get("reasoning_key", "reasoning_content")
    if reasoning_key is None:
        reasoning_key = "reasoning_content"
    if not isinstance(reasoning_key, str):
        errs.append(f"provider '{alias}': reasoning_key must be a string")

    reasoning_echo = raw.get("reasoning_echo", "auto")
    if reasoning_echo not in ("auto", "always", "never"):
        errs.append(
            f"provider '{alias}': reasoning_echo must be one of auto, always, never"
        )

    token_field = raw.get("token_field", "auto")
    if token_field not in ("auto", "max_tokens", "max_completion_tokens"):
        errs.append(
            f"provider '{alias}': token_field must be one of auto, max_tokens, max_completion_tokens"
        )

    headers_raw = raw.get("headers", {})
    headers: dict[str, str] = {}
    if headers_raw is None:
        headers = {}
    elif isinstance(headers_raw, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers_raw.items()
    ):
        headers = dict(headers_raw)
    else:
        errs.append(f"provider '{alias}': headers must be an object of string values")

    fallback = raw.get("fallback", False)
    if not isinstance(fallback, bool):
        errs.append(f"provider '{alias}': fallback must be a boolean")

    support_raw = raw.get("support_params")
    support_params: list[str] | None = None
    if support_raw is not None:
        if isinstance(support_raw, list) and all(isinstance(x, str) for x in support_raw):
            support_params = list(support_raw)
        else:
            errs.append(f"provider '{alias}': support_params must be a list of strings")

    deny_raw = raw.get("deny_params", [])
    deny_params: list[str] = []
    if deny_raw is None:
        deny_params = []
    elif isinstance(deny_raw, list) and all(isinstance(x, str) for x in deny_raw):
        deny_params = list(deny_raw)
    else:
        errs.append(f"provider '{alias}': deny_params must be a list of strings")

    weight = raw.get("weight", 1)
    if not isinstance(weight, int) or isinstance(weight, bool) or weight < 1:
        errs.append(f"provider '{alias}': weight must be an integer >= 1")
        weight = 1

    prompt_cache_key = raw.get("prompt_cache_key", False)
    if not isinstance(prompt_cache_key, bool):
        errs.append(f"provider '{alias}': prompt_cache_key must be a boolean")

    thinking_style = raw.get("thinking_style")
    if thinking_style is not None and thinking_style not in ("effort", "toggle"):
        errs.append(
            f"provider '{alias}': thinking_style must be one of effort, toggle, or null"
        )

    thinking_field = raw.get("thinking_field")
    if thinking_field is None and thinking_style == "toggle":
        thinking_field = "enable_thinking"
    if thinking_field is not None and not isinstance(thinking_field, str):
        errs.append(f"provider '{alias}': thinking_field must be a string")

    def _bool_field(name: str) -> bool:
        val = raw.get(name, False)
        if not isinstance(val, bool):
            errs.append(f"provider '{alias}': {name} must be a boolean")
            return False
        return val

    thinking_split = _bool_field("thinking_split")
    system_only_start = _bool_field("system_only_start")
    disabled = _bool_field("disabled")

    if errs:
        raise MiddleConfigError(errs)

    return ProviderConfig(
        alias=alias,
        type=provider_type if isinstance(provider_type, str) else "openai_legacy",
        model=model,
        url=url,
        api_key=api_key,
        max_context_size=int(max_context_size or settings.default_context_size),
        max_tokens=max_tokens,
        capabilities=capabilities,
        thinking_effort=thinking_effort,
        reasoning_key=reasoning_key,
        reasoning_echo=reasoning_echo,
        token_field=token_field,
        headers=headers,
        fallback=bool(fallback),
        support_params=support_params,
        deny_params=deny_params,
        weight=weight,
        prompt_cache_key=bool(prompt_cache_key),
        thinking_style=thinking_style,
        thinking_field=thinking_field,
        thinking_split=thinking_split,
        system_only_start=system_only_start,
        disabled=disabled,
    )


def _validate_settings(raw: dict[str, Any], warnings: list[str]) -> MiddleSettings:
    errs: list[str] = []
    settings = MiddleSettings()
    known = set(MiddleSettings.__dataclass_fields__.keys())

    for key in raw:
        if key not in known:
            warnings.append(f"unknown _middle setting '{key}' ignored")

    def _get(name: str, default: Any) -> Any:
        return raw[name] if name in raw else default

    host = _get("host", settings.host)
    if not isinstance(host, str) or not host.strip():
        errs.append("_middle.host must be a non-empty string")
    else:
        settings.host = host.strip()

    port = _get("port", settings.port)
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        errs.append("_middle.port must be an integer in 1..65535")
    else:
        settings.port = port

    ring = _get("ring", settings.ring)
    if ring not in ("round_robin", "priority"):
        errs.append("_middle.ring must be 'round_robin' or 'priority'")
    else:
        settings.ring = ring

    def _bool_setting(name: str) -> None:
        val = _get(name, getattr(settings, name))
        if not isinstance(val, bool):
            errs.append(f"_middle.{name} must be a boolean")
        else:
            setattr(settings, name, val)

    _bool_setting("session_pinning")
    _bool_setting("persist_state")
    _bool_setting("error_detail")
    _bool_setting("passthrough_unknown")
    _bool_setting("analyze")
    _bool_setting("stream_log")

    def _nonneg_number(name: str, *, allow_int_only: bool = False) -> None:
        val = _get(name, getattr(settings, name))
        if not _is_number(val) or val < 0:
            errs.append(f"_middle.{name} must be a number >= 0")
            return
        if allow_int_only:
            if not isinstance(val, int) or isinstance(val, bool):
                errs.append(f"_middle.{name} must be an integer >= 0")
                return
            setattr(settings, name, int(val))
        else:
            setattr(settings, name, float(val))

    _nonneg_number("pin_ttl_s")
    _nonneg_number("cooldown_base_s")
    _nonneg_number("cooldown_max_s")
    _nonneg_number("first_byte_timeout_s")
    _nonneg_number("idle_timeout_s")
    _nonneg_number("state_flush_ms", allow_int_only=True)
    _nonneg_number("connect_timeout_s")
    _nonneg_number("heartbeat_s")

    def _min_int(name: str, minimum: int) -> None:
        val = _get(name, getattr(settings, name))
        if not isinstance(val, int) or isinstance(val, bool) or val < minimum:
            errs.append(f"_middle.{name} must be an integer >= {minimum}")
        else:
            setattr(settings, name, val)

    _min_int("pin_max_entries", 1)
    _min_int("default_context_size", 1)
    _min_int("max_request_bytes", 1)
    _min_int("max_connections", 1)
    _min_int("max_keepalive_connections", 1)
    _min_int("analyze_max_requests", 1)

    analyze_output = _get("analyze_output", settings.analyze_output)
    if not isinstance(analyze_output, str):
        errs.append("_middle.analyze_output must be a string")
    else:
        settings.analyze_output = analyze_output

    stream_log_dir = _get("stream_log_dir", settings.stream_log_dir)
    if not isinstance(stream_log_dir, str):
        errs.append("_middle.stream_log_dir must be a string")
    else:
        settings.stream_log_dir = stream_log_dir

    analyze_format = _get("analyze_format", settings.analyze_format)
    if analyze_format not in ("auto", "json", "markdown"):
        errs.append("_middle.analyze_format must be one of auto, json, markdown")
    else:
        settings.analyze_format = analyze_format

    max_attempts = _get("max_attempts", settings.max_attempts)
    if max_attempts is not None:
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
            errs.append("_middle.max_attempts must be a positive integer or null")
        else:
            settings.max_attempts = max_attempts

    state_path = _get("state_path", settings.state_path)
    if not isinstance(state_path, str) or not state_path.strip():
        errs.append("_middle.state_path must be a non-empty string")
    else:
        settings.state_path = state_path

    auto_rotate_on = _get("auto_rotate_on", settings.auto_rotate_on)
    if not isinstance(auto_rotate_on, list) or not all(isinstance(x, str) for x in auto_rotate_on):
        errs.append("_middle.auto_rotate_on must be a list of strings")
    else:
        valid: list[str] = []
        for item in auto_rotate_on:
            if item in _ROTATE_KINDS:
                valid.append(item)
            else:
                warnings.append(
                    f"unknown _middle.auto_rotate_on entry '{item}' ignored"
                )
        settings.auto_rotate_on = valid

    if errs:
        raise MiddleConfigError(errs)
    return settings


def _compute_config_hash(providers: dict[str, ProviderConfig], settings: MiddleSettings) -> str:
    # Analyze-mode settings are intentionally excluded: toggling instrumentation
    # must not change the routing identity or invalidate the persisted state file.
    canonical = {
        "providers": [
            {
                "alias": p.alias,
                "type": p.type,
                "model": p.model,
                "url": p.url,
                "masked_key": mask_key(p.api_key),
                "max_context_size": p.max_context_size,
                "max_tokens": p.max_tokens,
                "capabilities": p.capabilities,
                "thinking_effort": p.thinking_effort,
                "reasoning_key": p.reasoning_key,
                "reasoning_echo": p.reasoning_echo,
                "token_field": p.token_field,
                "headers": p.headers,
                "fallback": p.fallback,
                "support_params": p.support_params,
                "deny_params": p.deny_params,
                "weight": p.weight,
                "prompt_cache_key": p.prompt_cache_key,
                "thinking_style": p.thinking_style,
                "thinking_field": p.thinking_field,
                "thinking_split": p.thinking_split,
                "system_only_start": p.system_only_start,
                "disabled": p.disabled,
            }
            for p in providers.values()
        ],
        "settings": {
            "host": settings.host,
            "port": settings.port,
            "ring": settings.ring,
            "session_pinning": settings.session_pinning,
            "pin_ttl_s": settings.pin_ttl_s,
            "cooldown_base_s": settings.cooldown_base_s,
            "cooldown_max_s": settings.cooldown_max_s,
            "first_byte_timeout_s": settings.first_byte_timeout_s,
            "idle_timeout_s": settings.idle_timeout_s,
            "persist_state": settings.persist_state,
            "state_path": settings.state_path,
            "state_flush_ms": settings.state_flush_ms,
            "pin_max_entries": settings.pin_max_entries,
            "default_context_size": settings.default_context_size,
            "auto_rotate_on": settings.auto_rotate_on,
            "error_detail": settings.error_detail,
            "passthrough_unknown": settings.passthrough_unknown,
            "max_request_bytes": settings.max_request_bytes,
            "max_attempts": settings.max_attempts,
            "connect_timeout_s": settings.connect_timeout_s,
            "heartbeat_s": settings.heartbeat_s,
            "max_connections": settings.max_connections,
            "max_keepalive_connections": settings.max_keepalive_connections,
        },
    }
    raw = orjson.dumps(canonical, option=orjson.OPT_SORT_KEYS)
    return xxhash.xxh3_64(raw).hexdigest()


def load_middle_config(
    path: str | Path, warnings: list[str] | None = None
) -> MiddleConfig:
    cfg_path = _resolve_config_path(path)
    try:
        text = cfg_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise MiddleConfigError(f"config file not found: {path} ({exc})") from exc

    collected_warnings: list[str] = []
    duplicate_keys: list[str] = []
    try:
        data = json.loads(
            text, object_pairs_hook=lambda pairs: _detect_duplicate_keys(pairs, duplicate_keys)
        )
    except json.JSONDecodeError as exc:
        raise MiddleConfigError(
            f"invalid JSON in middle config {cfg_path}: {exc.msg} at line {exc.lineno} column {exc.colno}"
        ) from exc

    for dup in duplicate_keys:
        collected_warnings.append(f"duplicate key '{dup}' in middle config")

    if not isinstance(data, dict):
        raise MiddleConfigError("middle config root must be a JSON object")

    if any(k in data for k in ("model", "url", "api_key")):
        raise MiddleConfigError(
            "this looks like a single provider config, not a middle config"
        )

    raw_middle = data.get("_middle", {})
    if raw_middle is None:
        raw_middle = {}
    if not isinstance(raw_middle, dict):
        raise MiddleConfigError("_middle must be a JSON object")

    settings = _validate_settings(raw_middle, collected_warnings)

    providers: dict[str, ProviderConfig] = {}
    errors: list[str] = []
    for alias, raw_provider in data.items():
        if alias == "_middle":
            continue
        if alias == "auto":
            errors.append("alias 'auto' is reserved")
            continue
        if alias.startswith("_"):
            errors.append(f"alias '{alias}' is reserved for middle internals")
            continue
        if not isinstance(raw_provider, dict):
            errors.append(f"provider '{alias}': value must be a JSON object")
            continue
        try:
            providers[alias] = _validate_provider(alias, raw_provider, settings, collected_warnings)
        except MiddleConfigError as exc:
            errors.extend(exc.messages)

    if not providers and not errors:
        errors.append("middle config must contain at least one provider")
    if errors:
        raise MiddleConfigError(errors)

    config_hash = _compute_config_hash(providers, settings)
    config = MiddleConfig(
        providers=providers,
        settings=settings,
        config_hash=config_hash,
        source_path=cfg_path,
        warnings=collected_warnings,
    )
    if warnings is not None:
        warnings.extend(collected_warnings)
    return config
