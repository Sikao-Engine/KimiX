"""Pure ring-queue / pin / cooldown logic for the middle-end."""

from __future__ import annotations

import math
import time
import xxhash
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from .config import MiddleConfig, ProviderConfig
from .errors import FailKind, ROTATE_KINDS, mask_key


class UnknownModelError(Exception):
    def __init__(self, model: str) -> None:
        self.model = model
        super().__init__(f"unknown model '{model}'")


@dataclass
class RingPick:
    provider: ProviderConfig
    ring_index: int
    from_pin: bool = False


@dataclass
class PinEntry:
    alias: str
    exp: float


@dataclass
class Selection:
    model: str
    mode: str  # "auto" | "explicit"
    session_key: str | None = None
    explicit_alias: str | None = None
    pin_alias: str | None = None


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                if part.get("type") in (None, "text", "input_text", "output_text") or "text" in part:
                    text = part.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "\n".join(parts)
    return ""


def _header_value(headers: Mapping[str, Any] | None, name: str) -> str | None:
    if not headers:
        return None
    lowered = name.lower()
    try:
        items = headers.items()
    except Exception:
        return None
    for key, value in items:
        if str(key).lower() == lowered:
            if isinstance(value, str) and value:
                return value
            return None
    return None


def extract_session_key(body: Mapping[str, Any], headers: Mapping[str, Any] | None) -> str | None:
    raw: str | None = None
    user = body.get("user") if isinstance(body, Mapping) else None
    if isinstance(user, str) and user:
        raw = user
    else:
        for header_name in (
            "x-kimix-session",
            "x-session-id",
            "x-opencode-session",
            "commandcode-session-id",
        ):
            value = _header_value(headers, header_name)
            if value:
                raw = value
                break
    if raw is None:
        messages = body.get("messages") if isinstance(body, Mapping) else None
        if not isinstance(messages, list):
            return None
        system_parts: list[str] = []
        first_user_text: str | None = None
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role == "system":
                text = _content_text(message.get("content"))
                if text:
                    system_parts.append(text)
            elif role == "user" and first_user_text is None:
                first_user_text = _content_text(message.get("content"))
        if first_user_text is None:
            return None
        system_text = "\n".join(system_parts)
        raw = system_text + "\x00" + first_user_text
    return xxhash.xxh3_64(raw.encode("utf-8")).hexdigest()


class ProviderRing:
    def __init__(
        self,
        config: MiddleConfig,
        *,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self.providers: dict[str, ProviderConfig] = dict(config.providers)
        self.ring_order: list[str] = list(config.ring_order)
        self.settings = config.settings
        self.now_fn = now_fn
        self.cursor: int = 0
        self.cooldown: dict[str, float] = {}
        self.consecutive_fail: dict[str, int] = {}
        self.pin_table: OrderedDict[str, PinEntry] = OrderedDict()
        self.param_memo: dict[str, set[str]] = {}
        self.reasoning_echo: dict[str, str] = {}
        self.recent_failures: deque[dict[str, Any]] = deque(maxlen=50)

    def first_index(self, alias: str) -> int:
        try:
            return self.ring_order.index(alias)
        except ValueError:
            return 0

    def extract_session_key(self, body: Mapping[str, Any], headers: Mapping[str, Any] | None) -> str | None:
        return extract_session_key(body, headers)

    # ── selection ────────────────────────────────────────────────────────

    def begin_selection(self, model: str, session_key: str | None) -> Selection:
        now = self.now_fn()
        if model == "auto":
            pin_alias: str | None = None
            if self.settings.session_pinning and session_key:
                entry = self.pin_table.get(session_key)
                if entry is not None and entry.exp > now:
                    provider = self.providers.get(entry.alias)
                    if provider is not None and not provider.disabled:
                        pin_alias = entry.alias
            return Selection(
                model=model,
                mode="auto",
                session_key=session_key,
                pin_alias=pin_alias,
            )
        if model in self.providers:
            return Selection(
                model=model,
                mode="explicit",
                session_key=session_key,
                explicit_alias=model,
            )
        raise UnknownModelError(model)

    def _all_cooling(self, tried: set[str], now: float) -> bool:
        candidates = [
            alias
            for alias, provider in self.providers.items()
            if alias not in tried and not provider.disabled
        ]
        if not candidates:
            return True
        return all(self.cooldown.get(alias, 0.0) > now for alias in candidates)

    def next_start(self, exclude: set[str], now: float | None = None) -> RingPick | None:
        return self._ring_pick(set(exclude), self.now_fn() if now is None else now)

    def _ring_pick(self, tried: set[str], now: float) -> RingPick | None:
        n = len(self.ring_order)
        if n == 0:
            return None
        cooling: list[tuple[float, int, ProviderConfig]] = []
        start = 0 if self.settings.ring == "priority" else self.cursor
        for step in range(n):
            idx = (start + step) % n
            alias = self.ring_order[idx]
            if alias in tried:
                continue
            provider = self.providers.get(alias)
            if provider is None or provider.disabled:
                continue
            exp = self.cooldown.get(alias, 0.0)
            if exp <= now:
                return RingPick(provider, idx, False)
            cooling.append((exp, idx, provider))
        if cooling:
            _, idx, provider = min(cooling, key=lambda item: (item[0], item[1]))
            return RingPick(provider, idx, False)
        return None

    def next_candidate(self, selection: Selection, tried: set[str]) -> RingPick | None:
        now = self.now_fn()
        if selection.mode == "explicit":
            alias = selection.explicit_alias or ""
            provider = self.providers.get(alias)
            if provider is None:
                return None
            if alias not in tried and not provider.disabled:
                return RingPick(provider, self.first_index(alias), False)
            if not provider.fallback:
                return None
            return self._ring_pick(tried, now)
        # auto
        if selection.pin_alias:
            pin_provider = self.providers.get(selection.pin_alias)
            if (
                pin_provider is not None
                and not pin_provider.disabled
                and selection.pin_alias not in tried
            ):
                exp = self.cooldown.get(selection.pin_alias, 0.0)
                if exp <= now or self._all_cooling(tried, now):
                    return RingPick(
                        pin_provider, self.first_index(selection.pin_alias), True
                    )
        return self._ring_pick(tried, now)

    def on_success(
        self,
        selection: Selection,
        pick: RingPick,
        session_key: str | None,
    ) -> None:
        now = self.now_fn()
        alias = pick.provider.alias
        self.cursor = (
            pick.ring_index if not pick.from_pin else self.first_index(alias)
        )
        if self.ring_order:
            self.cursor %= len(self.ring_order)
        self.consecutive_fail[alias] = 0
        self.cooldown.pop(alias, None)
        if self.settings.session_pinning and session_key:
            # clear expired pins opportunistically
            expired = [k for k, v in self.pin_table.items() if v.exp <= now]
            for key in expired:
                self.pin_table.pop(key, None)
            self.pin_table[session_key] = PinEntry(alias, now + float(self.settings.pin_ttl_s))
            self.pin_table.move_to_end(session_key)
            while len(self.pin_table) > int(self.settings.pin_max_entries):
                self.pin_table.popitem(last=False)

    def on_failure(
        self,
        selection: Selection | None,
        pick: RingPick,
        classified: Any,
        *,
        retry_after_s: float | None = None,
        now: float | None = None,
    ) -> None:
        kind = getattr(classified, "kind", None)
        if isinstance(kind, str):
            try:
                kind = FailKind(kind)
            except ValueError:
                return
        if kind not in ROTATE_KINDS:
            return
        now_ts = self.now_fn() if now is None else now
        alias = pick.provider.alias
        old = self.consecutive_fail.get(alias, 0)
        self.consecutive_fail[alias] = old + 1

        base = float(self.settings.cooldown_base_s)
        cap = float(self.settings.cooldown_max_s)
        if kind == FailKind.ROTATE_RATE:
            ra = retry_after_s if retry_after_s is not None else getattr(classified, "retry_after_s", None)
            if isinstance(ra, (int, float)) and not isinstance(ra, bool) and math.isfinite(ra) and ra >= 0:
                duration = float(ra)
            else:
                duration = base
        elif kind in (FailKind.ROTATE_QUOTA, FailKind.ROTATE_AUTH):
            duration = cap
        else:  # server / network / timeout
            duration = min(base * (2 ** old), cap)
        duration = max(0.0, duration)
        if duration > 0:
            self.cooldown[alias] = now_ts + duration
        if self.ring_order:
            self.cursor = (self.first_index(alias) + 1) % len(self.ring_order)
        self.recent_failures.append(
            {
                "ts": now_ts,
                "provider": alias,
                "kind": kind.value,
                "status": getattr(classified, "status", None),
                "code": getattr(classified, "code", None),
            }
        )

    # ── manual rotation / reset ──────────────────────────────────────────

    def rotate(self, to_alias: str | None = None, advance: int | None = None) -> None:
        if to_alias is not None:
            if to_alias not in self.providers:
                raise ValueError(f"unknown provider alias '{to_alias}'")
            self.cursor = self.first_index(to_alias)
            return
        if advance is not None:
            if not self.ring_order:
                self.cursor = 0
            else:
                self.cursor = (self.cursor + int(advance)) % len(self.ring_order)

    def clear_runtime_state(self) -> None:
        self.cursor = 0
        self.cooldown.clear()
        self.consecutive_fail.clear()
        self.pin_table.clear()
        self.param_memo.clear()
        self.reasoning_echo.clear()
        self.recent_failures.clear()

    # ── views ────────────────────────────────────────────────────────────

    def cursor_view(self) -> dict[str, Any]:
        alias = self.ring_order[self.cursor] if self.ring_order else None
        return {"index": self.cursor, "alias": alias}

    def cooldown_summary(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        now_ts = self.now_fn() if now is None else now
        summary: dict[str, dict[str, Any]] = {}
        for alias, provider in self.providers.items():
            exp = self.cooldown.get(alias, 0.0)
            remaining = max(0.0, exp - now_ts)
            summary[alias] = {
                "ok": (not provider.disabled) and remaining <= 0,
                "cooldown_s": int(math.ceil(remaining)),
            }
        return summary

    def providers_view(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        now_ts = self.now_fn() if now is None else now
        view: dict[str, dict[str, Any]] = {}
        for alias, provider in self.providers.items():
            exp = self.cooldown.get(alias, 0.0)
            remaining = max(0.0, exp - now_ts)
            try:
                host = urlsplit(provider.url).hostname or ""
            except ValueError:
                host = ""
            view[alias] = {
                "upstream_model": provider.model,
                "host": host,
                "masked_key": mask_key(provider.api_key),
                "ok": (not provider.disabled) and remaining <= 0,
                "cooldown": int(math.ceil(remaining)),
                "fallback": provider.fallback,
                "disabled": provider.disabled,
                "weight": provider.weight,
            }
        return view

    def state_view(self, now: float | None = None) -> dict[str, Any]:
        return {
            "cursor": self.cursor_view(),
            "cooldown": dict(self.cooldown),
            "consecutive_fail": dict(self.consecutive_fail),
            "pin_count": len(self.pin_table),
            "pin_table": {
                key: {"alias": entry.alias, "exp": entry.exp}
                for key, entry in self.pin_table.items()
            },
            "param_memo": {
                alias: sorted(values) for alias, values in self.param_memo.items()
            },
            "reasoning_echo": dict(self.reasoning_echo),
            "recent_failures": list(self.recent_failures),
        }

    # ── snapshot / restore ───────────────────────────────────────────────

    def snapshot(self, config_hash: str) -> dict[str, Any]:
        now = self.now_fn()
        return {
            "schema": 1,
            "config_hash": config_hash,
            "saved_at": time.time(),
            "cursor": self.cursor_view(),
            "pin_table": {
                key: {"alias": entry.alias, "exp": entry.exp}
                for key, entry in self.pin_table.items()
                if entry.exp > now
            },
            "cooldown": {
                alias: exp for alias, exp in self.cooldown.items() if exp > now
            },
            "param_memo": {
                alias: sorted(values)
                for alias, values in self.param_memo.items()
                if values
            },
            "reasoning_echo": {
                alias: value
                for alias, value in self.reasoning_echo.items()
                if value in ("always", "never")
            },
        }

    def restore(self, state: dict | None, config_hash: str) -> None:
        self.cursor = 0
        self.cooldown.clear()
        self.consecutive_fail.clear()
        self.pin_table.clear()
        self.param_memo.clear()
        self.reasoning_echo.clear()
        self.recent_failures.clear()

        if not isinstance(state, dict) or state.get("schema") != 1:
            return
        now = self.now_fn()

        raw_pins = state.get("pin_table")
        if isinstance(raw_pins, dict):
            for key, value in raw_pins.items():
                if not isinstance(key, str) or not isinstance(value, dict):
                    continue
                alias = value.get("alias")
                exp = value.get("exp")
                if not isinstance(alias, str) or alias not in self.providers:
                    continue
                if (
                    not isinstance(exp, (int, float))
                    or isinstance(exp, bool)
                    or not math.isfinite(float(exp))
                    or float(exp) <= now
                ):
                    continue
                self.pin_table[key] = PinEntry(alias, float(exp))

        raw_cd = state.get("cooldown")
        if isinstance(raw_cd, dict):
            for alias, exp in raw_cd.items():
                if alias not in self.providers:
                    continue
                if (
                    not isinstance(exp, (int, float))
                    or isinstance(exp, bool)
                    or not math.isfinite(float(exp))
                ):
                    continue
                if float(exp) > now:
                    self.cooldown[alias] = float(exp)

        raw_memo = state.get("param_memo")
        if isinstance(raw_memo, dict):
            for alias, values in raw_memo.items():
                if alias not in self.providers or not isinstance(values, list):
                    continue
                cleaned = {v for v in values if isinstance(v, str) and v}
                if cleaned:
                    self.param_memo[alias] = cleaned

        raw_echo = state.get("reasoning_echo")
        if isinstance(raw_echo, dict):
            for alias, value in raw_echo.items():
                if alias in self.providers and value in ("always", "never"):
                    self.reasoning_echo[alias] = value

        if state.get("config_hash") != config_hash:
            # Config changed: keep existing-alias pins/cooldowns/memos, reset cursor.
            self.cursor = 0
            return

        cur = state.get("cursor")
        if isinstance(cur, dict):
            alias = cur.get("alias")
            index = cur.get("index")
            if (
                isinstance(alias, str)
                and alias in self.providers
                and isinstance(index, int)
                and not isinstance(index, bool)
                and 0 <= index < len(self.ring_order)
                and self.ring_order[index] == alias
            ):
                self.cursor = index
            elif isinstance(alias, str) and alias in self.providers:
                self.cursor = self.first_index(alias)
