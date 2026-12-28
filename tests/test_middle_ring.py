from __future__ import annotations

import math
from pathlib import Path

import orjson
import pytest
import xxhash

from kimix.middle.errors import ClassifiedError, FailKind, mask_key
from kimix.middle.ring import (
    PinEntry,
    ProviderRing,
    RingPick,
    UnknownModelError,
    extract_session_key,
)
from middle_helpers import default_settings, make_middle_config, make_provider


def _classified(kind: FailKind, *, status: int | None = 500, code: str | None = None):
    return ClassifiedError(
        kind=kind, status=status, code=code, message="boom", excerpt="boom"
    )


def _ring(tmp_path: Path, providers: dict, **settings):
    merged = default_settings(tmp_path, **settings)
    _, cfg = make_middle_config(tmp_path, providers, **merged)
    clock = [1000.0]
    ring = ProviderRing(cfg, now_fn=lambda: clock[0])
    return cfg, ring, clock


def test_ring_order_weight_expansion(tmp_path: Path) -> None:
    cfg, ring, _ = _ring(
        tmp_path,
        {
            "a": make_provider("a", weight=2),
            "b": make_provider("b", weight=1),
            "c": make_provider("c", weight=3),
        },
    )
    assert cfg.ring_order == ["a", "a", "b", "c", "c", "c"]
    assert ring.ring_order == cfg.ring_order
    assert ring.first_index("b") == 2


def test_next_start_skips_exclude_cooling_and_disabled(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path,
        {
            "a": make_provider("a"),
            "b": make_provider("b"),
            "c": make_provider("c", disabled=True),
        },
    )
    assert ring.next_start(set()).provider.alias == "a"
    assert ring.next_start({"a"}).provider.alias == "b"
    ring.cooldown["b"] = clock[0] + 100
    assert ring.next_start({"a"}).provider.alias == "b"  # all remaining cooling -> earliest
    ring.cooldown["a"] = clock[0] + 50
    # Both a and b cooling: earliest expiry wins (a at +50)
    pick = ring.next_start(set())
    assert pick is not None and pick.provider.alias == "a"
    assert ring.next_start({"a", "b"}) is None


def test_disabled_provider_never_picked(tmp_path: Path) -> None:
    _, ring, _ = _ring(
        tmp_path,
        {"a": make_provider("a", disabled=True), "b": make_provider("b")},
    )
    assert ring.next_start(set()).provider.alias == "b"


def test_on_success_updates_cursor_resets_failures_and_pin(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
    )
    pin_hash = extract_session_key({"user": "session-1"}, {})
    selection = ring.begin_selection("auto", pin_hash)
    pick = ring.next_candidate(selection, set())
    assert pick is not None and pick.provider.alias == "a"
    ring.consecutive_fail["a"] = 3
    ring.cooldown["a"] = clock[0] + 500
    ring.on_success(selection, pick, pin_hash)
    assert ring.cursor == 0
    assert ring.consecutive_fail["a"] == 0
    assert "a" not in ring.cooldown
    assert pin_hash in ring.pin_table
    assert ring.pin_table[pin_hash].alias == "a"
    assert ring.pin_table[pin_hash].exp == clock[0] + ring.settings.pin_ttl_s

    pick_b = RingPick(ring.providers["b"], ring.first_index("b"))
    ring.on_success(selection, pick_b, pin_hash)
    assert ring.cursor == ring.first_index("b")
    assert ring.pin_table[pin_hash].alias == "b"


def test_cooldown_formulas(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
        cooldown_base_s=30,
        cooldown_max_s=100,
    )
    now = clock[0]

    # 429 with Retry-After
    pick = RingPick(ring.providers["a"], 0)
    ring.on_failure(
        None,
        pick,
        _classified(FailKind.ROTATE_RATE, status=429),
        retry_after_s=12.0,
        now=now,
    )
    assert ring.cooldown["a"] == now + 12.0
    assert ring.consecutive_fail["a"] == 1
    assert ring.cursor == 1

    # 429 without Retry-After -> base
    ring.on_failure(
        None,
        RingPick(ring.providers["b"], 1),
        _classified(FailKind.ROTATE_RATE, status=429),
        now=now,
    )
    assert ring.cooldown["b"] == now + 30

    # quota / auth -> max
    ring.on_failure(
        None,
        RingPick(ring.providers["a"], 0),
        _classified(FailKind.ROTATE_QUOTA, status=402),
        now=now,
    )
    assert ring.cooldown["a"] == now + 100
    ring.on_failure(
        None,
        RingPick(ring.providers["a"], 0),
        _classified(FailKind.ROTATE_AUTH, status=401),
        now=now,
    )
    assert ring.cooldown["a"] == now + 100

    # server/network/timeout -> exponential base*2^old capped at max
    _, ring2, clock2 = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
        cooldown_base_s=30,
        cooldown_max_s=100,
    )
    now2 = clock2[0]
    pick_a = RingPick(ring2.providers["a"], 0)
    ring2.on_failure(None, pick_a, _classified(FailKind.ROTATE_SERVER), now=now2)
    assert ring2.cooldown["a"] == now2 + 30
    ring2.on_failure(None, pick_a, _classified(FailKind.ROTATE_SERVER), now=now2)
    assert ring2.cooldown["a"] == now2 + 60
    ring2.on_failure(None, pick_a, _classified(FailKind.ROTATE_SERVER), now=now2)
    assert ring2.cooldown["a"] == now2 + 100  # capped
    ring2.on_failure(None, pick_a, _classified(FailKind.ROTATE_NETWORK), now=now2)
    assert ring2.cooldown["a"] == now2 + 100
    ring2.on_failure(None, pick_a, _classified(FailKind.ROTATE_TIMEOUT), now=now2)
    assert ring2.cooldown["a"] == now2 + 100

    # deterministic failure is a no-op
    before = dict(ring2.cooldown)
    ring2.on_failure(
        None, pick_a, _classified(FailKind.DETERMINISTIC, status=400), now=now2
    )
    assert ring2.cooldown == before


def test_recent_failures_are_bounded_and_masked(tmp_path: Path) -> None:
    _, ring, clock = _ring(tmp_path, {"a": make_provider("a")})
    pick = RingPick(ring.providers["a"], 0)
    for i in range(60):
        ring.on_failure(
            None,
            pick,
            _classified(FailKind.ROTATE_RATE, status=429, code=f"c{i}"),
            now=clock[0] + i,
        )
    assert len(ring.recent_failures) == 50
    entry = ring.recent_failures[-1]
    assert set(entry) == {"ts", "provider", "kind", "status", "code"}
    dumped = orjson.dumps(list(ring.recent_failures)).decode()
    assert "sk-a-0123456789" not in dumped


def test_session_key_extraction_order_and_hashing() -> None:
    body_user = {"user": "user-1", "messages": [{"role": "user", "content": "hi"}]}
    expected_user = xxhash.xxh3_64(b"user-1").hexdigest()
    assert extract_session_key(body_user, {}) == expected_user
    assert extract_session_key(body_user, {"x-session-id": "ignored"}) == expected_user

    expected_header = xxhash.xxh3_64(b"session-h").hexdigest()
    assert (
        extract_session_key({}, {"x-kimix-session": "session-h"}) == expected_header
    )
    assert (
        extract_session_key(
            {}, {"x-session-id": "session-h", "x-opencode-session": "other"}
        )
        == expected_header
    )
    assert (
        extract_session_key({}, {"x-opencode-session": "session-h"})
        == expected_header
    )
    assert (
        extract_session_key({}, {"CommandCode-Session-Id": "session-h"})
        == expected_header
    )
    assert extract_session_key({}, {}) is None

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]
    expected_fallback = xxhash.xxh3_64(b"sys\x00first").hexdigest()
    assert extract_session_key({"messages": messages}, {}) == expected_fallback
    assert extract_session_key({"messages": []}, {}) is None
    assert len(expected_user) == 16


def test_pin_lru_ttl_and_hit(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
        pin_max_entries=2,
        pin_ttl_s=100,
    )
    pin_s1 = extract_session_key({"user": "s1"}, {})
    pin_s2 = extract_session_key({"user": "s2"}, {})
    pin_s3 = extract_session_key({"user": "s3"}, {})
    selection = ring.begin_selection("auto", pin_s1)
    pick = ring.next_candidate(selection, set())
    assert pick.provider.alias == "a"
    ring.on_success(selection, pick, pin_s1)
    ring.on_success(selection, RingPick(ring.providers["b"], 1), pin_s2)
    ring.on_success(selection, RingPick(ring.providers["b"], 1), pin_s3)
    assert len(ring.pin_table) == 2
    assert pin_s3 in ring.pin_table
    assert pin_s1 not in ring.pin_table
    selection_s3 = ring.begin_selection("auto", pin_s3)
    assert selection_s3.pin_alias == "b"
    first_pick = ring.next_candidate(selection_s3, set())
    assert first_pick is not None and first_pick.provider.alias == "b"
    assert first_pick.from_pin is True

    # TTL expiry: pin no longer selected
    clock[0] += 1000
    selection_s3_expired = ring.begin_selection("auto", pin_s3)
    assert selection_s3_expired.pin_alias is None


def test_pin_cooldown_skipped_until_all_cooling(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path, {"a": make_provider("a"), "b": make_provider("b")}
    )
    pin_key = extract_session_key({"user": "s1"}, {})
    selection = ring.begin_selection("auto", pin_key)
    ring.on_success(selection, RingPick(ring.providers["a"], 0), pin_key)
    ring.cooldown["a"] = clock[0] + 50

    sel = ring.begin_selection("auto", pin_key)
    assert sel.pin_alias == "a"
    pick = ring.next_candidate(sel, set())
    assert pick.provider.alias == "b"  # a cooling, b healthy

    ring.cooldown["b"] = clock[0] + 80
    sel2 = ring.begin_selection("auto", pin_key)
    pick2 = ring.next_candidate(sel2, set())
    assert pick2.provider.alias == "a"
    assert pick2.from_pin is True


def test_pin_failure_migrates_on_success(tmp_path: Path) -> None:
    _, ring, _ = _ring(
        tmp_path, {"a": make_provider("a"), "b": make_provider("b")}
    )
    pin_key = extract_session_key({"user": "s1"}, {})
    selection = ring.begin_selection("auto", pin_key)
    ring.on_success(selection, RingPick(ring.providers["a"], 0), pin_key)
    sel = ring.begin_selection("auto", pin_key)
    pick = ring.next_candidate(sel, set())
    assert pick.from_pin and pick.provider.alias == "a"
    tried = {"a"}
    ring.on_failure(sel, pick, _classified(FailKind.ROTATE_SERVER))
    next_pick = ring.next_candidate(sel, tried)
    assert next_pick is not None and next_pick.provider.alias == "b"
    ring.on_success(sel, next_pick, pin_key)
    assert ring.pin_table[pin_key].alias == "b"


def test_session_pinning_disabled_is_pure_round_robin(tmp_path: Path) -> None:
    _, ring, _ = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
        session_pinning=False,
    )
    pin_key = extract_session_key({"user": "s1"}, {})
    selection = ring.begin_selection("auto", pin_key)
    pick_a = ring.next_candidate(selection, set())
    ring.on_success(selection, pick_a, pin_key)
    assert not ring.pin_table
    assert ring.begin_selection("auto", pin_key).pin_alias is None


def test_explicit_fallback_semantics(tmp_path: Path) -> None:
    _, ring, _ = _ring(
        tmp_path,
        {
            "a": make_provider("a", fallback=False),
            "b": make_provider("b", fallback=True),
        },
    )
    sel_a = ring.begin_selection("a", None)
    first = ring.next_candidate(sel_a, set())
    assert first is not None and first.provider.alias == "a"
    assert ring.next_candidate(sel_a, {"a"}) is None

    sel_b = ring.begin_selection("b", None)
    first_b = ring.next_candidate(sel_b, set())
    assert first_b is not None and first_b.provider.alias == "b"
    next_b = ring.next_candidate(sel_b, {"b"})
    assert next_b is not None and next_b.provider.alias == "a"

    with pytest.raises(UnknownModelError):
        ring.begin_selection("unknown", None)


def test_explicit_pin_ignores_cooldown_on_first_attempt(tmp_path: Path) -> None:
    _, ring, clock = _ring(tmp_path, {"a": make_provider("a")})
    ring.cooldown["a"] = clock[0] + 500
    sel = ring.begin_selection("a", None)
    pick = ring.next_candidate(sel, set())
    assert pick is not None and pick.provider.alias == "a"


def test_auto_ignores_provider_fallback_flag(tmp_path: Path) -> None:
    _, ring, _ = _ring(
        tmp_path,
        {
            "a": make_provider("a", fallback=False),
            "b": make_provider("b", fallback=False),
        },
    )
    sel = ring.begin_selection("auto", None)
    p1 = ring.next_candidate(sel, set())
    p2 = ring.next_candidate(sel, {"a"})
    assert p1.provider.alias == "a"
    assert p2 is not None and p2.provider.alias == "b"
    assert ring.next_candidate(sel, {"a", "b"}) is None


def test_priority_ring_mode_starts_from_declaration_order(tmp_path: Path) -> None:
    _, ring, _ = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
        ring="priority",
    )
    ring.cursor = 1
    sel = ring.begin_selection("auto", None)
    pick = ring.next_candidate(sel, set())
    assert pick.provider.alias == "a"


def test_manual_rotate_and_clear(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path, {"a": make_provider("a"), "b": make_provider("b")}
    )
    ring.rotate(to_alias="b")
    assert ring.cursor == 1
    ring.rotate(advance=1)
    assert ring.cursor == 0
    ring.rotate(advance=-1)
    assert ring.cursor == 1
    with pytest.raises(ValueError):
        ring.rotate(to_alias="missing")

    ring.cooldown["a"] = clock[0] + 10
    ring.pin_table["k"] = PinEntry("a", clock[0] + 10)
    ring.param_memo["a"] = {"logit_bias"}
    ring.reasoning_echo["a"] = "always"
    ring.clear_runtime_state()
    assert ring.cursor == 0
    assert ring.cooldown == {}
    assert not ring.pin_table
    assert ring.param_memo == {}
    assert ring.reasoning_echo == {}
    assert not ring.recent_failures


def test_snapshot_and_restore_roundtrip(tmp_path: Path) -> None:
    cfg, ring, clock = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
    )
    key = "session-hex"
    ring.cursor = 1
    ring.cooldown["a"] = clock[0] + 100
    ring.pin_table[key] = PinEntry("b", clock[0] + 200)
    ring.param_memo["a"] = {"logit_bias"}
    ring.reasoning_echo["b"] = "always"
    snap = ring.snapshot(cfg.config_hash)
    assert snap["schema"] == 1
    assert snap["config_hash"] == cfg.config_hash
    assert snap["cursor"] == {"index": 1, "alias": "b"}
    assert "a" in snap["cooldown"]
    assert snap["param_memo"] == {"a": ["logit_bias"]}
    dumped = orjson.dumps(snap).decode()
    assert "sk-a-0123456789" not in dumped

    _, ring2, _ = _ring(tmp_path, {"a": make_provider("a"), "b": make_provider("b")})
    ring2.restore(snap, cfg.config_hash)
    assert ring2.cursor == 1
    assert ring2.cooldown["a"] == clock[0] + 100
    assert ring2.pin_table[key].alias == "b"
    assert ring2.param_memo["a"] == {"logit_bias"}
    assert ring2.reasoning_echo["b"] == "always"


def test_restore_schema_mismatch_is_empty(tmp_path: Path) -> None:
    cfg, ring, _ = _ring(tmp_path, {"a": make_provider("a")})
    ring.restore({"schema": 2, "cursor": {"index": 0, "alias": "a"}}, cfg.config_hash)
    assert ring.cursor == 0
    assert not ring.pin_table
    assert not ring.cooldown
    ring.restore(None, cfg.config_hash)
    assert ring.cursor == 0


def test_restore_config_hash_change_partial_retention(tmp_path: Path) -> None:
    cfg, ring, clock = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
    )
    key = "pin-key"
    ring.cursor = 1
    ring.cooldown["a"] = clock[0] + 100
    ring.pin_table[key] = PinEntry("a", clock[0] + 200)
    ring.pin_table["deleted_pin"] = PinEntry("deleted", clock[0] + 200)
    ring.cooldown["deleted"] = clock[0] + 100
    ring.param_memo["a"] = {"logit_bias"}
    ring.param_memo["deleted"] = {"x"}
    ring.reasoning_echo["b"] = "never"
    ring.reasoning_echo["deleted"] = "always"
    snap = ring.snapshot(cfg.config_hash)

    _, ring2, _ = _ring(tmp_path, {"a": make_provider("a"), "b": make_provider("b")})
    ring2.restore(snap, "different-hash")
    assert ring2.cursor == 0  # reset on config change
    assert key in ring2.pin_table and ring2.pin_table[key].alias == "a"
    assert "deleted" not in ring2.cooldown
    assert ring2.cooldown["a"] == clock[0] + 100
    assert ring2.param_memo == {"a": {"logit_bias"}}
    assert ring2.reasoning_echo == {"b": "never"}


def test_restore_cursor_validation(tmp_path: Path) -> None:
    cfg, ring, _ = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
    )
    ring.restore(
        {
            "schema": 1,
            "config_hash": cfg.config_hash,
            "cursor": {"index": 1, "alias": "a"},  # index points to b -> fallback first_index(a)
            "pin_table": {"k": "bad", "k2": {"alias": "missing", "exp": 9999999999}},
            "cooldown": {"a": "bad", "missing": 9999999999},
        },
        cfg.config_hash,
    )
    assert ring.cursor == ring.first_index("a")
    assert not ring.pin_table
    assert not ring.cooldown


def test_views_and_cooldown_summary(tmp_path: Path) -> None:
    _, ring, clock = _ring(
        tmp_path,
        {"a": make_provider("a"), "b": make_provider("b")},
    )
    ring.cooldown["a"] = clock[0] + 25
    providers = ring.providers_view(clock[0])
    assert providers["a"]["upstream_model"] == "m-a"
    assert providers["a"]["host"] == "a.test"
    assert providers["a"]["masked_key"] == mask_key("sk-a-0123456789")
    assert providers["a"]["ok"] is False
    assert providers["a"]["cooldown"] == 25
    assert providers["b"]["ok"] is True
    dumped = orjson.dumps(providers).decode()
    assert "sk-a-0123456789" not in dumped

    summary = ring.cooldown_summary(clock[0])
    assert summary["a"] == {"ok": False, "cooldown_s": 25}
    assert summary["b"] == {"ok": True, "cooldown_s": 0}

    state = ring.state_view(clock[0])
    for key in (
        "cursor",
        "cooldown",
        "consecutive_fail",
        "pin_count",
        "pin_table",
        "param_memo",
        "reasoning_echo",
        "recent_failures",
    ):
        assert key in state
    assert state["cursor"] == {"index": 0, "alias": "a"}
