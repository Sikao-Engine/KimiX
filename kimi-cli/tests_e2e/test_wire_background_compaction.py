"""E2E: background (async) compaction must never race the interactive turn.

Regression for the "``Start...`` and nothing happens" hang:

The async compaction manager used to launch its full-history summarization
request from the *step prologue*, i.e. microseconds before the turn's own
request. With a provider that serializes (or throttles) concurrent requests the
interactive request sat behind that bulk prefill: no reasoning token, no output,
until a ``ConnectTimeout``/``APITimeoutError`` killed the step and the session
restarted — and the compaction re-armed immediately, so it never recovered.

This test drives the real CLI (wire protocol) against a real provider
(``D:/ds_ali.json`` by default) with a context that is deliberately above
``L_soft`` from the very first step, and asserts on the recorded request trace:

1. the first outbound LLM request of the turn is ``kind="loop"`` — the
   foreground request always goes first;
2. no ``kind="compaction"`` request appears before it;
3. the bulk summarization does still happen, at the turn boundary.

Set ``KIMIX_E2E_REAL_PROVIDER=0`` to skip, or ``KIMIX_E2E_PROVIDER_CONFIG`` to
point at another provider JSON.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from tests_e2e.wire_helpers import (
    WireProcess,
    make_home_dir,
    make_work_dir,
    send_initialize,
    start_wire,
)

DEFAULT_PROVIDER_CONFIG = Path("D:/ds_ali.json")
PROVIDER_CONFIG_ENV = "KIMIX_E2E_PROVIDER_CONFIG"
REAL_PROVIDER_ENV = "KIMIX_E2E_REAL_PROVIDER"

_SESSION_ID = "e2e-bg-compaction"
_COMPACTION_WAIT_S = 60.0
_TURN_WAIT_S = 180.0


def _provider_path() -> Path:
    override = os.getenv(PROVIDER_CONFIG_ENV)
    return Path(override) if override else DEFAULT_PROVIDER_CONFIG


def _load_provider_or_skip() -> dict[str, Any]:
    if os.getenv(REAL_PROVIDER_ENV) == "0":
        pytest.skip(f"real-provider e2e disabled via {REAL_PROVIDER_ENV}=0")
    path = _provider_path()
    if not path.is_file():
        pytest.skip(f"provider config not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("model") or not data.get("url"):
        pytest.skip(f"provider config {path} lacks model/url")
    return data


def _inline_config(provider: dict[str, Any]) -> str:
    """Core ``Config`` JSON built from a kimix-style provider file.

    ``max_context_size`` is reduced to 40k: the (large) system prompt plus two
    short turns (~17k tokens) crosses ``0.3 * 40k = 12k`` while staying far below
    the 95% hard threshold (~33k), so the *background* compaction path is armed
    at the second turn boundary and no blocking compaction ever runs.
    """
    base_url = provider.get("url") or provider.get("base_url")
    model: dict[str, Any] = {
        "model": provider["model"],
        "max_context_size": 40_000,
    }
    if provider.get("capabilities"):
        model["capabilities"] = list(provider["capabilities"])
    llm_provider: dict[str, Any] = {
        "type": provider["type"],
        "base_url": base_url,
        "api_key": provider.get("api_key") or "",
    }
    if provider.get("custom_headers"):
        llm_provider["custom_headers"] = dict(provider["custom_headers"])
    config: dict[str, Any] = {
        "model": model,
        "provider": llm_provider,
        "max_tokens": 4_096,
        "thinking_effort": provider.get("thinking_effort") or "max",
        "loop_control": {
            "async_compaction_enabled": True,
            "async_compaction_soft_ratio": 0.3,
            "async_compaction_request_timeout_s": 120.0,
            # Keep the assertions deterministic: no cooldown may suppress the
            # turn-boundary dispatch this test is watching for.
            "async_compaction_preempt_cooldown_s": 0.0,
            "async_compaction_restart_cooldown_s": 0.0,
            "async_compaction_await_ready_timeout_s": 2.0,
            "compaction_trigger_ratio": 0.95,
            "reserved_context_size": 1_000,
            "context_pruning_enabled": False,
            "max_steps_per_turn": 2,
            "verification_gate_enabled": False,
            "todo_reminder_enabled": False,
            "todo_compact_injection_enabled": False,
            "prefix_freeze_enabled": True,
        },
    }
    return json.dumps(config)


def _collect_until_response(
    wire: WireProcess, response_id: str, *, timeout_s: float
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Like ``collect_until_response`` but tolerant of long quiet periods.

    A real provider may pause for tens of seconds between stream events, so a
    short per-read timeout aborts the turn spuriously; here only the overall
    deadline is enforced.
    """
    messages: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out waiting for response {response_id!r}")
        try:
            message = wire.read_json(timeout=min(remaining, 5.0))
        except TimeoutError:
            continue
        if message.get("method") in {"event", "request"}:
            messages.append(message)
        if message.get("id") == response_id:
            return message, messages


def _read_wire_trace(wire_path: Path) -> tuple[list[dict[str, Any]], list[bool]]:
    """Return ``(llm_requests, turn_active_flags)`` in file (= dispatch) order.

    ``turn_active_flags[i]`` is True when the i-th outbound LLM request was
    recorded between a ``TurnBegin`` and its ``TurnEnd`` — i.e. *while the user's
    turn owned the provider*.
    """
    requests: list[dict[str, Any]] = []
    active_flags: list[bool] = []
    if not wire_path.is_file():
        return requests, active_flags
    turn_active = False
    for line in wire_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or ('"LLMRequest"' not in line and '"Turn' not in line):
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        message = record.get("message")
        if not isinstance(message, dict):
            continue
        message_type = message.get("type")
        if message_type == "TurnBegin":
            turn_active = True
            continue
        if message_type == "TurnEnd":
            turn_active = False
            continue
        if message_type != "LLMRequest":
            continue
        payload = message.get("payload")
        if isinstance(payload, dict):
            requests.append(payload)
            active_flags.append(turn_active)
    return requests, active_flags


def _wait_for_compaction_request(
    wire_path: Path, *, timeout_s: float
) -> tuple[list[dict[str, Any]], list[bool]]:
    deadline = time.monotonic() + timeout_s
    requests, active_flags = _read_wire_trace(wire_path)
    while time.monotonic() < deadline:
        if any(req.get("kind") == "compaction" for req in requests):
            return requests, active_flags
        time.sleep(0.25)
        requests, active_flags = _read_wire_trace(wire_path)
    return requests, active_flags


def _text_of(message: dict[str, Any]) -> str:
    """Extract streamed text from a wire ``event`` message (``ContentPart``).

    Wire shape: ``{"method": "event", "params": {"type": "ContentPart",
    "payload": {"type": "text", "text": ...}}}``.
    """
    if message.get("method") != "event":
        return ""
    params = message.get("params")
    if not isinstance(params, dict) or params.get("type") != "ContentPart":
        return ""
    payload = params.get("payload")
    if not isinstance(payload, dict) or payload.get("type") != "text":
        return ""
    return str(payload.get("text") or "")


def test_background_compaction_never_precedes_the_turn(tmp_path: Path) -> None:
    provider = _load_provider_or_skip()
    home_dir = make_home_dir(tmp_path)
    work_dir = make_work_dir(tmp_path)
    wire_file = work_dir / ".kimix_cache" / _SESSION_ID / "wire.jsonl"

    wire = start_wire(
        config_text=_inline_config(provider),
        config_path=None,
        work_dir=work_dir,
        home_dir=home_dir,
        extra_args=["--session", _SESSION_ID],
        yolo=True,
    )
    try:
        send_initialize(wire)
        texts: list[str] = []
        turn_times: list[float] = []
        for turn, prompt_id in enumerate(("p1", "p2"), start=1):
            wire.send_json(
                {
                    "jsonrpc": "2.0",
                    "id": prompt_id,
                    "method": "prompt",
                    "params": {"user_input": f"Reply with exactly: OK (turn {turn})"},
                }
            )
            started = time.monotonic()
            response, messages = _collect_until_response(
                wire, prompt_id, timeout_s=_TURN_WAIT_S
            )
            turn_times.append(time.monotonic() - started)

            assert "error" not in response, f"prompt {prompt_id} failed: {response}"
            status = (response.get("result") or {}).get("status")
            assert status in {"finished", "max_steps_reached", None}, response
            texts.append("".join(_text_of(msg) for msg in messages).strip())

        assert any(texts), f"the turns produced no text output: {texts!r}"
        # A wedged turn used to sit on a dead connection for ~70 s and then
        # restart the session; a healthy turn is far below this bound.
        assert max(turn_times) < _TURN_WAIT_S, (
            f"turn took {max(turn_times):.1f}s (provider stalled?)"
        )

        # The async compaction needs >= 3 history messages, so it is armed at the
        # boundary of the second turn. Poll while the process is still alive.
        requests, active_flags = _wait_for_compaction_request(
            wire_file, timeout_s=_COMPACTION_WAIT_S
        )
    finally:
        wire.close()

    assert requests, "no LLMRequest trace was recorded"
    kinds = [req.get("kind") for req in requests]
    assert kinds[0] == "loop", f"the first outbound request must be the turn's own: {kinds}"

    # THE regression: a bulk summarization request may only be dispatched once
    # the turn has fully resolved. The buggy build launched it from the step
    # prologue, i.e. while the turn was still active and before that turn's own
    # request, which is what made the CLI sit on "Start..." with no token.
    inside_turn = [
        (idx, req)
        for idx, (req, active) in enumerate(zip(requests, active_flags, strict=True))
        if req.get("kind") == "compaction" and active
    ]
    assert not inside_turn, (
        "background compaction was dispatched inside an active turn: "
        f"{[(i, r.get('turn_step')) for i, r in inside_turn]} (kinds={kinds})"
    )

    # The feature must still be alive: the summarization runs at a turn boundary.
    assert "compaction" in kinds, (
        "background compaction never ran; the async compaction path is not exercised "
        f"(kinds={kinds})"
    )
    compaction_req = requests[kinds.index("compaction")]
    assert compaction_req.get("turn_step") is None, compaction_req
    assert compaction_req.get("message_count", 0) >= 1, compaction_req
