"""Context inspector (``/context``) and completion-report renderer (``/summary``).

Phase 5 B6.  Renders (terminal Markdown or ``--json``):

* total active context tokens vs the model window and compaction trigger;
* a breakdown by category — system prompt, tool schemas (active vs deferred),
  active constraints, working state, memories injected, conversation messages,
  tool outputs (inline vs elided ``prune_ref`` vs durable ``art_...``);
* the top 10 largest items with token cost and retention reason;
* pruned/dropped counts and cumulative task spend from ``TaskTokenLedger``.

It also renders Phase 4's :class:`CompletionReport` for ``/summary`` using
``soul._last_completion_report`` when available, otherwise building one
deterministically from the acceptance-criteria store, working state, edit
artifacts and the token ledger.
"""

from __future__ import annotations

import time
from typing import Any

import orjson
import regex as re

from kimi_cli.soul.task_plan import CompletionReport, build_completion_report
from kimi_cli.utils.tokens import (
    count_message_tokens,
    count_tokens,
    count_tool_tokens,
    estimate_request_overhead,
)

__all__ = [
    "build_soul_completion_report",
    "collect_context_report",
    "get_soul_completion_report",
    "render_completion_report",
    "render_context_report",
]

_ARTIFACT_RE = re.compile(r"art_[0-9a-f]{16}")
_ELIDED_MARKERS = ("prune_ref", "ref=prune_", "[elided", "[recalled:")


def _safe(fn: Any, default: Any = None) -> Any:
    try:
        return fn()
    except Exception:
        return default


def _llm_window(soul: Any) -> int:
    runtime = getattr(soul, "_runtime", None)
    llm = getattr(runtime, "llm", None)
    window = getattr(llm, "max_context_size", 0) if llm is not None else 0
    return int(window) if isinstance(window, int) and not isinstance(window, bool) else 0


def _message_text(msg: Any) -> str:
    try:
        text = msg.extract_text(" ")
    except Exception:
        text = ""
    if text:
        return str(text)
    parts: list[str] = []
    for part in getattr(msg, "content", []) or []:
        t = getattr(part, "text", None)
        if isinstance(t, str):
            parts.append(t)
    return "\n".join(parts)


def _classify_tool_output(text: str) -> str:
    if any(marker in text for marker in _ELIDED_MARKERS):
        return "elided"
    if _ARTIFACT_RE.search(text):
        return "durable"
    return "inline"


def _message_reason(msg: Any, text: str, idx: int, total: int) -> str:
    role = getattr(msg, "role", "user")
    if role == "user":
        if "[memory]" in text or "[auto-memory]" in text:
            return "auto-retrieved memory reminder"
        if "<system-reminder>" in text:
            return "injected system-reminder"
        return "user turn input"
    if role == "assistant":
        return "assistant response (tool calls)" if getattr(msg, "tool_calls", None) else "assistant response"
    if role == "tool":
        kind = _classify_tool_output(text)
        if kind == "elided":
            return "elided prune_ref (recoverable via recall)"
        if kind == "durable":
            return "durable artifact reference (art_...)"
        tail_floor = max(0, total - 6)
        return "tool output inline (recent tail)" if idx >= tail_floor else "tool output inline"
    return f"{role} message"


def collect_context_report(soul: Any) -> dict[str, Any]:
    """Collect a structured, JSON-serializable context inspection report."""
    model: str | None = None
    get_model = getattr(soul, "model_name", None)
    if callable(get_model):
        model = _safe(get_model)
    if not isinstance(model, str) or not model:
        model = None

    history = []
    context = getattr(soul, "_context", None)
    if context is not None:
        history = list(_safe(lambda: context.history, []) or [])

    # ── system prompt ────────────────────────────────────────────────────
    system_prompt = ""
    builder = getattr(soul, "_build_live_system_prompt", None)
    if callable(builder):
        system_prompt = str(_safe(builder, "") or "")
    if not system_prompt:
        agent = getattr(soul, "_agent", None)
        getter = getattr(agent, "get_system_prompt", None)
        if callable(getter):
            system_prompt = str(_safe(getter, "") or "")
    system_tokens = count_tokens(system_prompt, model=model) if system_prompt else 0

    # ── tool schemas (active vs deferred) ────────────────────────────────
    agent = getattr(soul, "_agent", None)
    toolset = getattr(agent, "toolset", None)
    active_tools: list[Any] = []
    deferred_names: list[str] = []
    if toolset is not None:
        sorted_prop = getattr(toolset, "sorted_tools", None)
        if sorted_prop is not None:
            active_tools = list(sorted_prop)
        else:
            active_tools = list(getattr(toolset, "tools", []) or [])
        deferred_prop = getattr(toolset, "deferred_tools", None)
        if deferred_prop is not None:
            try:
                deferred_names = sorted(str(name) for name in deferred_prop)
            except Exception:
                deferred_names = []
    active_tool_tokens = count_tool_tokens(active_tools, model=model) if active_tools else 0

    # ── active constraints / working state ───────────────────────────────
    constraints_text = ""
    ledger = getattr(soul, "_constraint_ledger", None)
    if ledger is not None:
        render = getattr(ledger, "render_for_prompt", None)
        if callable(render):
            lc = getattr(soul, "_loop_control", None)
            max_tokens = int(getattr(lc, "constraint_ledger_max_tokens", 500) or 500)
            constraints_text = str(_safe(lambda: render(max_tokens=max_tokens), "") or "")
    constraint_tokens = count_tokens(constraints_text, model=model) if constraints_text else 0

    working_state_text = ""
    ws = getattr(soul, "_working_state_store", None)
    if ws is not None:
        render_compact = getattr(ws, "render_compact", None)
        if callable(render_compact):
            working_state_text = str(_safe(lambda: render_compact(max_tokens=450), "") or "")
        else:
            to_dict = getattr(ws, "to_dict", None)
            if callable(to_dict):
                data = _safe(to_dict, {})
                working_state_text = orjson.dumps(data).decode("utf-8") if data else ""
    working_state_tokens = (
        count_tokens(working_state_text, model=model) if working_state_text else 0
    )

    # ── memories injected (tracked + visible reminder messages) ──────────
    last_injection = getattr(soul, "_last_memory_injection", None)
    injected_tokens = 0
    injected_count = 0
    if isinstance(last_injection, dict):
        try:
            injected_tokens = int(last_injection.get("tokens") or 0)
            injected_count = int(last_injection.get("count") or 0)
        except Exception:
            injected_tokens = 0
            injected_count = 0
    reminder_messages = 0
    reminder_tokens = 0

    # ── messages / tool outputs ──────────────────────────────────────────
    conversation_tokens = 0
    tool_tokens_total = 0
    tool_inline_tokens = 0
    tool_inline_count = 0
    tool_elided_tokens = 0
    tool_elided_count = 0
    tool_durable_tokens = 0
    tool_durable_count = 0
    durable_refs: list[str] = []
    top_items: list[dict[str, Any]] = []

    def _per_message_tokens(msg: Any) -> int:
        try:
            return int(count_message_tokens([msg], model=model))
        except Exception:
            return count_tokens(_message_text(msg), model=model)

    total_messages = len(history)
    for idx, msg in enumerate(history):
        text = _message_text(msg)
        tokens = _per_message_tokens(msg)
        role = str(getattr(msg, "role", "user"))
        reason = _message_reason(msg, text, idx, total_messages)
        if role == "tool":
            tool_tokens_total += tokens
            kind = _classify_tool_output(text)
            if kind == "elided":
                tool_elided_tokens += tokens
                tool_elided_count += 1
            elif kind == "durable":
                tool_durable_tokens += tokens
                tool_durable_count += 1
                durable_refs.extend(_ARTIFACT_RE.findall(text))
            else:
                tool_inline_tokens += tokens
                tool_inline_count += 1
        else:
            conversation_tokens += tokens
            if role == "user" and ("[memory]" in text or "[auto-memory]" in text):
                reminder_messages += 1
                reminder_tokens += tokens
        top_items.append(
            {
                "kind": f"message:{role}",
                "label": f"message[{idx}] {role}",
                "tokens": tokens,
                "reason": reason,
            }
        )

    # Non-message fixed items participate in the top-10 list too.
    if system_tokens:
        top_items.append(
            {
                "kind": "system_prompt",
                "label": "system prompt",
                "tokens": system_tokens,
                "reason": "frozen prefix (PrefixFreezeWindow)",
            }
        )
    if active_tool_tokens:
        top_items.append(
            {
                "kind": "tool_schemas",
                "label": f"tool schemas ({len(active_tools)} active)",
                "tokens": active_tool_tokens,
                "reason": "active tool declarations",
            }
        )
    if constraint_tokens:
        top_items.append(
            {
                "kind": "constraints",
                "label": "active constraints",
                "tokens": constraint_tokens,
                "reason": "live constraint ledger (survives compaction)",
            }
        )
    if working_state_tokens:
        top_items.append(
            {
                "kind": "working_state",
                "label": "working state",
                "tokens": working_state_tokens,
                "reason": "structured working state (deterministic)",
            }
        )
    top_items.sort(key=lambda item: (-int(item.get("tokens", 0)), str(item.get("label", ""))))
    top10 = top_items[:10]

    # ── totals / window / trigger ────────────────────────────────────────
    estimated_messages = conversation_tokens + tool_tokens_total
    request_overhead = 0
    try:
        if system_prompt or active_tools:
            request_overhead = int(
                estimate_request_overhead(system_prompt, active_tools, model=model)
            )
    except Exception:
        request_overhead = system_tokens + active_tool_tokens
    computed_total = estimated_messages + request_overhead
    reported_tokens = 0
    if context is not None:
        raw = _safe(lambda: context.token_count_with_pending, 0)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            reported_tokens = int(raw)
    total_tokens = reported_tokens if reported_tokens > 0 else computed_total
    window = _llm_window(soul)
    usage_ratio = (total_tokens / window) if window > 0 else 0.0
    compaction_trigger = 0
    threshold_fn = getattr(soul, "_compaction_threshold", None)
    if callable(threshold_fn):
        raw_trigger = _safe(threshold_fn, 0)
        if isinstance(raw_trigger, (int, float)) and not isinstance(raw_trigger, bool):
            if raw_trigger < 1e15:
                compaction_trigger = int(raw_trigger)

    breakdown = {
        "system_prompt": {"tokens": system_tokens, "chars": len(system_prompt)},
        "tool_schemas": {
            "tokens": active_tool_tokens,
            "active_count": len(active_tools),
            "deferred_count": len(deferred_names),
        },
        "active_constraints": {
            "tokens": constraint_tokens,
            "chars": len(constraints_text),
        },
        "working_state": {
            "tokens": working_state_tokens,
            "chars": len(working_state_text),
        },
        "memories_injected": {
            "tokens": max(injected_tokens, reminder_tokens),
            "injected_count": injected_count,
            "reminder_messages": reminder_messages,
            "reminder_tokens": reminder_tokens,
            "last_injection": dict(last_injection) if isinstance(last_injection, dict) else None,
        },
        "conversation_messages": {
            "tokens": conversation_tokens,
            "count": total_messages,
            "tool_tokens": tool_tokens_total,
        },
        "tool_outputs": {
            "inline_tokens": tool_inline_tokens,
            "inline_count": tool_inline_count,
            "elided_tokens": tool_elided_tokens,
            "elided_count": tool_elided_count,
            "durable_tokens": tool_durable_tokens,
            "durable_count": tool_durable_count,
            "durable_refs": sorted(set(durable_refs))[:20],
        },
    }

    # ── pruning + spend ──────────────────────────────────────────────────
    prune_stats = getattr(soul, "_prune_stats", None)
    stats = (
        dict(prune_stats)
        if isinstance(prune_stats, dict)
        else {"dropped": 0, "elided": 0, "freed_tokens": 0, "compactions": 0}
    )
    pruned_total = int(stats.get("dropped", 0)) + int(stats.get("elided", 0))

    spend: dict[str, Any] = {}
    ledger = getattr(soul, "_token_ledger", None)
    if ledger is None:
        runtime = getattr(soul, "_runtime", None)
        ledger = getattr(runtime, "token_ledger", None)
    if ledger is not None and hasattr(ledger, "totals"):
        totals = _safe(ledger.totals)
        if totals is not None:
            to_dict = getattr(totals, "to_dict", None)
            if callable(to_dict):
                spend = dict(_safe(to_dict, {}) or {})
            elif isinstance(totals, dict):
                spend = dict(totals)

    return {
        "generated_at": time.time(),
        "model": model,
        "context": {
            "total_tokens": total_tokens,
            "reported_tokens": reported_tokens,
            "computed_tokens": computed_total,
            "window_tokens": window,
            "usage_ratio": usage_ratio,
            "compaction_trigger_tokens": compaction_trigger,
        },
        "breakdown": breakdown,
        "top_items": top10,
        "pruning": {
            "pruned_or_dropped": pruned_total,
            "dropped": int(stats.get("dropped", 0)),
            "elided": int(stats.get("elided", 0)),
            "freed_tokens": int(stats.get("freed_tokens", 0)),
            "compactions": int(stats.get("compactions", 0)),
            "active_elided_messages": tool_elided_count,
        },
        "spend": spend,
    }


def render_context_report(report: dict[str, Any], *, json_mode: bool = False) -> str:
    """Render a collected report as terminal Markdown or JSON."""
    if json_mode:
        return orjson.dumps(report, option=orjson.OPT_INDENT_2).decode("utf-8")
    ctx = report.get("context") or {}
    total = int(ctx.get("total_tokens") or 0)
    window = int(ctx.get("window_tokens") or 0)
    ratio = float(ctx.get("usage_ratio") or 0.0)
    trigger = int(ctx.get("compaction_trigger_tokens") or 0)
    lines: list[str] = ["## Context Inspector"]
    if window > 0:
        lines.append(
            f"Total active context: **{total:,}** / **{window:,}** tokens "
            f"({ratio * 100:.1f}%) — compaction triggers at {trigger:,} tokens"
        )
    else:
        lines.append(f"Total active context: **{total:,}** tokens (window unknown)")
    if report.get("model"):
        lines.append(f"Model: `{report['model']}`")
    bd = report.get("breakdown") or {}
    system = bd.get("system_prompt") or {}
    tools = bd.get("tool_schemas") or {}
    constraints = bd.get("active_constraints") or {}
    ws = bd.get("working_state") or {}
    memories = bd.get("memories_injected") or {}
    conv = bd.get("conversation_messages") or {}
    tool_out = bd.get("tool_outputs") or {}
    lines.extend(
        [
            "",
            "### Breakdown by category",
            "| Category | Tokens | Details |",
            "|---|---:|---|",
            f"| System prompt | {int(system.get('tokens') or 0):,} | {int(system.get('chars') or 0):,} chars |",
            f"| Tool schemas | {int(tools.get('tokens') or 0):,} | "
            f"{int(tools.get('active_count') or 0)} active, "
            f"{int(tools.get('deferred_count') or 0)} deferred |",
            f"| Active constraints | {int(constraints.get('tokens') or 0):,} | live constraint ledger |",
            f"| Working state | {int(ws.get('tokens') or 0):,} | structured working_state.json |",
            f"| Memories injected | {int(memories.get('tokens') or 0):,} | "
            f"{int(memories.get('injected_count') or 0)} hit(s), "
            f"{int(memories.get('reminder_messages') or 0)} reminder message(s) |",
            f"| Conversation messages | {int(conv.get('tokens') or 0):,} | "
            f"{int(conv.get('count') or 0)} message(s) |",
            f"| Tool outputs | "
            f"{int(tool_out.get('inline_tokens') or 0) + int(tool_out.get('elided_tokens') or 0) + int(tool_out.get('durable_tokens') or 0):,} | "
            f"inline {int(tool_out.get('inline_count') or 0)}, "
            f"elided {int(tool_out.get('elided_count') or 0)}, "
            f"durable {int(tool_out.get('durable_count') or 0)} |",
        ]
    )
    lines.extend(["", "### Top 10 largest items"])
    top_items = report.get("top_items") or []
    if not top_items:
        lines.append("(no context items)")
    else:
        for rank, item in enumerate(top_items[:10], start=1):
            lines.append(
                f"{rank}. `{item.get('label')}` — {int(item.get('tokens') or 0):,} tokens "
                f"— {item.get('reason')}"
            )
    pruning = report.get("pruning") or {}
    lines.extend(["", "### Pruning & spend"])
    lines.append(
        f"- Pruned/dropped: {int(pruning.get('pruned_or_dropped') or 0):,} "
        f"(dropped {int(pruning.get('dropped') or 0)}, elided {int(pruning.get('elided') or 0)}, "
        f"freed {int(pruning.get('freed_tokens') or 0):,} tokens, "
        f"compactions {int(pruning.get('compactions') or 0)})"
    )
    spend = report.get("spend") or {}
    if spend:
        lines.append(
            f"- Cumulative task spend: {int(spend.get('total_tokens') or 0):,} tokens, "
            f"${float(spend.get('total_cost_usd') or 0.0):.4f} "
            f"({int(spend.get('calls') or 0)} call(s))"
        )
    else:
        lines.append("- Cumulative task spend: (no token ledger)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Completion report (/summary)
# ---------------------------------------------------------------------------


def _ledger_totals(soul: Any) -> dict[str, Any] | None:
    ledger = getattr(soul, "_token_ledger", None)
    if ledger is None:
        runtime = getattr(soul, "_runtime", None)
        ledger = getattr(runtime, "token_ledger", None)
    if ledger is None or not hasattr(ledger, "totals"):
        return None
    totals = _safe(ledger.totals)
    if totals is None:
        return None
    to_dict = getattr(totals, "to_dict", None)
    if callable(to_dict):
        data = _safe(to_dict)
        return dict(data) if isinstance(data, dict) else None
    if isinstance(totals, dict):
        return dict(totals)
    return None


def _working_state_checks_as_evidence(ws: Any) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    raw = getattr(ws, "checks", None)
    if not isinstance(raw, list):
        return checks
    for item in raw[-30:]:
        if not isinstance(item, dict):
            continue
        checks.append(
            {
                "command": str(item.get("cmd") or ""),
                "exit_code": item.get("exit_code"),
                "passed": bool(item.get("passed")),
                "timestamp": item.get("ts"),
                "tool": str(item.get("tool") or ""),
            }
        )
    return checks


def _edit_artifacts_for_session(soul: Any) -> list[dict[str, Any]]:
    try:
        from kimi_cli.tools.file.scope_guard import read_edit_artifacts

        runtime = getattr(soul, "_runtime", None)
        session = getattr(runtime, "session", None)
        if session is None:
            return []
        records = read_edit_artifacts(session)
        return [r for r in records if isinstance(r, dict)]
    except Exception:
        return []


def build_soul_completion_report(soul: Any) -> dict[str, Any]:
    """Build a structured CompletionReport dict from current soul state."""
    ws = getattr(soul, "_working_state_store", None)
    changed: list[str] = []
    if ws is not None:
        raw_changed = getattr(ws, "changed_files", None)
        if isinstance(raw_changed, dict):
            changed = list(raw_changed.keys())
    criteria_store = getattr(soul, "_acceptance_criteria_store", None)
    pre_existing: list[str] = []
    try:
        from kimi_cli.repo.env_recon import load_cached_env_recon

        runtime = getattr(soul, "_runtime", None)
        session = getattr(runtime, "session", None)
        work_dir = getattr(session, "work_dir", None)
        if work_dir is not None:
            env = load_cached_env_recon(str(work_dir))
            raw = getattr(env, "pre_existing_failures", None) if env is not None else None
            if isinstance(raw, (list, tuple)):
                pre_existing = [str(x) for x in raw if str(x).strip()]
    except Exception:
        pass
    blocker = getattr(soul, "_last_blocker_report", None)
    if not isinstance(blocker, dict):
        blocker = None
    turn_id = ""
    get_turn = getattr(soul, "_current_turn_id", None)
    if isinstance(get_turn, str):
        turn_id = get_turn
    try:
        report: CompletionReport = build_completion_report(
            turn_id=turn_id,
            criteria_store=criteria_store,
            changed_files=changed,
            edit_artifacts=_edit_artifacts_for_session(soul),
            verification_checks=_working_state_checks_as_evidence(ws),
            token_totals=_ledger_totals(soul),
            pre_existing_failures=pre_existing,
            blocker_report=blocker,
        )
        return report.to_dict()
    except Exception:
        return CompletionReport(turn_id=turn_id).to_dict()


def get_soul_completion_report(soul: Any) -> dict[str, Any]:
    """Return the latest completion report, building one when absent."""
    cached = getattr(soul, "_last_completion_report", None)
    if isinstance(cached, dict) and cached:
        return dict(cached)
    gate = getattr(soul, "_verification_gate", None)
    gate_report = getattr(gate, "last_completion_report", None) if gate is not None else None
    if gate_report is not None and hasattr(gate_report, "to_dict"):
        data = _safe(gate_report.to_dict)
        if isinstance(data, dict) and data:
            return dict(data)
    return build_soul_completion_report(soul)


def render_completion_report(report: dict[str, Any], *, json_mode: bool = False) -> str:
    """Render a completion report dict as terminal Markdown or JSON."""
    if json_mode:
        return orjson.dumps(report, option=orjson.OPT_INDENT_2).decode("utf-8")
    lines: list[str] = ["## Summary — Completion Report"]
    if report.get("turn_id"):
        lines.append(f"Turn: `{report['turn_id']}`")
    # Acceptance criteria
    criteria = report.get("criteria") or []
    summary = report.get("criteria_summary") or {}
    lines.extend(["", "### Acceptance criteria"])
    if criteria:
        lines.append(
            f"Summary: total={summary.get('total', len(criteria))}, "
            f"verified={summary.get('verified', 0)}, pending={summary.get('pending', 0)}, "
            f"failed={summary.get('failed', 0)}, waived={summary.get('waived', 0)}, "
            f"blocked={summary.get('blocked', 0)}"
        )
        for item in criteria[:12]:
            lines.append(
                f"- [{item.get('status', 'pending')}] {item.get('id', '?')}: "
                f"{item.get('text', '')}"
            )
    else:
        lines.append("(no acceptance criteria recorded)")
    # Modified files / diff stat
    changed = report.get("changed_files") or []
    lines.extend(["", "### Modified files / diff stat"])
    if changed:
        for item in changed[:20]:
            lines.append(
                f"- `{item.get('path', '?')}` "
                f"(+{int(item.get('additions') or 0)}/-{int(item.get('deletions') or 0)}, "
                f"{int(item.get('patches') or 0)} patch(es))"
            )
    else:
        lines.append("(no modified files recorded)")
    # Executed checks & exit codes
    checks = report.get("verification_commands") or []
    lines.extend(["", "### Executed checks & exit codes"])
    if checks:
        for item in checks[-15:]:
            verdict = "PASS" if item.get("passed") else "FAIL"
            cmd = str(item.get("command") or item.get("tool") or "?")
            lines.append(f"- `{cmd[:180]}` — {verdict} (exit {item.get('exit_code')})")
    else:
        lines.append("(no verification checks recorded)")
    # Unverified risks / pre-existing failures
    risks = report.get("unverified_risks") or []
    pre = report.get("pre_existing_failures") or []
    lines.extend(["", "### Unverified risks"])
    if risks:
        lines.extend(f"- {risk}" for risk in risks[:12])
    else:
        lines.append("(none)")
    if pre:
        lines.append("Pre-existing failures:")
        lines.extend(f"- {item}" for item in pre[:10])
    # Tokens & cost
    totals = report.get("token_totals") or {}
    total_tokens = report.get("total_tokens")
    if not total_tokens and isinstance(totals, dict):
        total_tokens = totals.get("total_tokens")
    total_cost = report.get("total_cost_usd")
    if not total_cost and isinstance(totals, dict):
        total_cost = totals.get("total_cost_usd")
    lines.extend(
        [
            "",
            "### Tokens & cost",
            f"- Total tokens: {int(total_tokens or 0):,}",
            f"- USD cost: ${float(total_cost or 0.0):.4f}",
        ]
    )
    if report.get("blocker_report"):
        blocker = report["blocker_report"]
        lines.append(
            f"- Blocker: {blocker.get('blocker_type', 'unknown')} — "
            f"{blocker.get('recommended_user_action', '')}"
        )
    return "\n".join(lines)
