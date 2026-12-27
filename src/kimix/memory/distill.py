"""Task distillation pipeline: evidence package, prompt contract, bundle apply."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import orjson
import regex as re
import xxhash

from .errors import NotFoundError, ValidationError
from .git_env import (
    changed_files_between,
    default_base_rev,
    probe_git_repo,
    run_git,
    snapshot_for_rev,
)
from .hashing import canonical_json
from .models import DistillOptions, normalize_body
from .native_bridge import memory_compat
from .paths import normalize_repo_path
from .redact import redact_secrets
from .service import RepomemService, open_repomem

CURATOR_ACTIONS = ("SKIP", "ADD", "PATCH_DELTA", "SUPERSEDE", "LINK_ONLY")
_ACTION_SPLIT_RE = re.compile(r"(?:base=[^\s]+)|[^\s:]+", re.IGNORECASE)
_FENCE_RE = re.compile(
    r"```(?:json[ \t]+)?repomem-distill-v1[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(
    r"<repomem-distill-v1>(.*?)</repomem-distill-v1>",
    re.DOTALL | re.IGNORECASE,
)


def parse_distill_args(raw: str) -> DistillOptions:
    """Parse '/distill[:active|draft|dry-run|base=<rev>]' argument tail."""
    opts = DistillOptions()
    if not raw or not raw.strip():
        return opts
    focus_parts: list[str] = []
    for tok in _ACTION_SPLIT_RE.findall(raw.strip()):
        low = tok.lower()
        if low == "active":
            opts.lifecycle_mode = "active"
        elif low == "draft":
            opts.lifecycle_mode = "draft"
        elif low in ("dry-run", "dry_run", "dryrun"):
            opts.dry_run = True
        elif low.startswith("base="):
            val = tok.split("=", 1)[1].strip()
            if val:
                opts.base_rev = val
        else:
            focus_parts.append(tok)
    opts.focus = " ".join(focus_parts).strip()
    return opts


def _extract_session_signals(session: Any) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]], list[str], str]:
    ref_paths: set[str] = set()
    verification: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    completion = ""
    if session is None:
        return [], [], [], [], ""
    try:
        from kimix.utils import collect_tool_invocations, session_history

        for inv in collect_tool_invocations(session):
            args = inv.arguments or {}
            tname = str(inv.tool_name).lower()
            for key in ("path", "file_path", "target_file", "filename"):
                v = args.get(key)
                if isinstance(v, str) and v.strip():
                    ref_paths.add(v.replace("\\", "/")[:300])
            cmd = inv.command
            out_text = redact_secrets(str(inv.output or inv.message or ""))[:400]
            safe_cmd = redact_secrets(cmd)[:300] if cmd else ""
            if cmd and any(k in cmd.lower() for k in ("pytest", " test", "tsc", "mypy", "ruff", "cargo test", "go test", "npm test")):
                verification.append({
                    "command": safe_cmd,
                    "exit_code": 1 if inv.is_error else 0,
                    "summary": out_text,
                })
            if inv.is_error and cmd:
                failed.append({
                    "attempt": safe_cmd,
                    "signal": out_text or "non-zero exit",
                    "why_rejected": "Command exited with an error in session tool output",
                })
            if tname in ("memory_search", "repomem_query") and out_text:
                for m in re.finditer(r"\bmem_[A-Za-z0-9]{4,64}\b", out_text):
                    used_ids.add(m.group(0))
        hist = session_history(session)
        hist_str = canonical_json([m if isinstance(m, dict) else str(getattr(m, "content", m)) for m in hist[-80:]])
        for m in re.finditer(r"\bmem_[A-Za-z0-9]{4,64}\b", hist_str):
            used_ids.add(m.group(0))
    except Exception:
        pass
    try:
        soul = getattr(getattr(session, "_cli", None), "soul", None)
        if soul is not None:
            from kimi_cli.soul.context_inspector import get_soul_completion_report

            rep = get_soul_completion_report(soul)
            if rep is not None:
                completion = str(getattr(rep, "summary", "") or rep)[:2000]
    except Exception:
        pass
    return sorted(ref_paths)[:80], verification[:30], failed[:30], sorted(used_ids), completion


def build_evidence_package(
    service: RepomemService,
    *,
    session: Any = None,
    base_rev: str | None = None,
    focus: str = "",
    max_diff_chars: int = 16000,
) -> dict[str, Any]:
    """Collect deterministic redacted TaskEvidencePackage from git + session context."""
    info = probe_git_repo(service.info.root)
    if info.repo_id == "repo_unborn_pending":
        info.repo_id = service.info.repo_id
    eff_base = base_rev or default_base_rev(info)
    target_snap = snapshot_for_rev(info, "worktree", service.store)
    if eff_base == "UNBORN":
        base_rev_id = f"ws:unborn:{info.repo_id}"
        changed = [
            {"path": path, "status": "A"}
            for path, data in target_snap.get("file_blobs", []) if data is not None
        ]
        diff_text = ""
    else:
        from .git_env import resolve_commit_sha

        sha = resolve_commit_sha(info.root, eff_base)
        base_rev_id = f"commit:{sha}"
        changed = changed_files_between(info, sha, "worktree")
        rc, out, _ = run_git(["diff", "-M", "--unified=3", sha, "--"], info.root)
        diff_text = redact_secrets(out.decode("utf-8", errors="replace"))[:max_diff_chars] if rc == 0 else ""

    ref_paths, verification, failed, used_ids, completion = _extract_session_signals(session)

    query_parts: list[str] = []
    if focus:
        query_parts.append(focus)
    for ch in changed[:12]:
        stem = Path(str(ch["path"])).stem
        if stem and stem not in query_parts:
            query_parts.append(stem)
    search_q = " ".join(query_parts).strip() or "lesson experience pitfall"
    similar_cards: list[dict[str, Any]] = []
    try:
        sr = service.search(query=search_q, top_k=8, lifecycles=("active", "draft"))
        for c in sr.get("cards", []):
            similar_cards.append({
                "id": c["id"],
                "version": c["version"],
                "kind": c["kind"],
                "title": c["title"],
                "rule_preview": c["rule_preview"],
                "anchors": c.get("anchors", []),
            })
    except Exception:
        similar_cards = []

    return {
        "schema_version": 1,
        "repo_id": info.repo_id,
        "branch": info.branch,
        "worktree_id": info.worktree_id,
        "base_rev_id": base_rev_id,
        "result_rev_id": str(target_snap["snapshot_id"]),
        "changed_files": changed[:200],
        "diff_summary": diff_text,
        "referenced_paths": ref_paths,
        "verification": verification,
        "failed_attempts": failed,
        "completion_report": redact_secrets(completion),
        "similar_memories": similar_cards,
        "used_memory_ids": used_ids,
        "focus": redact_secrets(focus),
    }


def build_distill_prompt(evidence: dict[str, Any], opts: DistillOptions) -> str:
    ev_json = canonical_json(evidence)
    lifecycle_instruction = (
        "The Python handler will apply your proposed lifecycle policy: "
        + ("PROMOTE only test_verified items with explicit code anchors to active; keep others draft."
           if opts.lifecycle_mode == "active"
           else "save all new entries as draft for review.")
    )
    focus_line = f"\nUser focus hint: {redact_secrets(opts.focus)}\n" if opts.focus else ""
    return (
        "You are running RepoMem /distill. Inspect your FULL current conversation context above together with "
        "the embedded TaskEvidencePackage (git diff, changed files, verification commands, failed attempts, and "
        "existing similar memories). Do NOT modify source files during distillation.\n"
        f"{focus_line}\n"
        "Produce durable RepoMem memories as incremental deltas (never rewrite an existing memory wholesale):\n"
        "1. At most ONE task_summary: historical record with body fields goal (string), constraints (string[] — "
        "an array of strings, never one joined string), root_cause (string), approach (string), final_change_summary "
        "(string), failed_attempts (string[]), verification (string[]), and code_evidence (string[] of file:line "
        "references — put structured code anchor objects in task_summary.anchors, NOT in body.code_evidence), "
        "pinned at the result revision. Ground failed_attempts and verification strictly in real tool outputs, "
        "never LLM self-praise.\n"
        "2. Zero to N reusable lesson / experience / pitfall / decision / fact items. ZERO items is ideal when the "
        "task was trivial, obvious, or already fully expressed by the code itself — do not invent noise.\n"
        "3. Every lesson/experience/pitfall body MUST include: when, symptom, rule (or steps[]), why, dont, verify, "
        "not_applicable_when. Every decision/fact body MUST use a different schema: non-empty 'statement' (string, "
        "required), 'rationale' (string), 'alternatives_rejected' (string[]), 'not_applicable_when' (string) — do NOT "
        "use lesson fields without 'statement'. Bind verifiable code_links via anchors with rel='applies_to' or "
        "'tested_by' (and optional 'counterexample' for rejected approaches).\n"
        "4. Compare each candidate against similar_memories in the evidence and choose a Curator action:\n"
        "   - SKIP: already covered or low value\n"
        "   - ADD: genuinely new topic\n"
        "   - PATCH_DELTA: field-level incremental patch on target_memory_id with base_version and changes{} "
        "(only changed fields; never rewrite unrelated fields)\n"
        "   - SUPERSEDE: replaces an outdated memory (target_memory_id + base_version)\n"
        "   - LINK_ONLY: only add a link to existing memory via link={dst_id, rel} or an anchor\n"
        "5. trust_level MUST be 'test_verified' ONLY when backed by a passing test/verification command in tool "
        "outputs; otherwise 'agent_inferred'.\n"
        "6. NEVER store secrets, API keys, credentials, tokens, or ephemeral debug noise.\n"
        f"7. {lifecycle_instruction}\n\n"
        "OUTPUT CONTRACT: Respond with exactly one fenced code block tagged repomem-distill-v1 containing valid "
        "JSON of this exact shape (you may add a short summary sentence after the block):\n"
        "```repomem-distill-v1\n"
        '{"schema_version": 1, '
        '"task_summary": {"title": "...", "body": {"goal": "...", "constraints": ["..."]}, "trust_level": "agent_inferred", '
        '"anchors": [{"path": "src/x.py", "start_line": 1, "end_line": 20, "rel": "evidence_at"}]}, '
        '"items": [{"action": "ADD", "kind": "pitfall", "title": "...", "body": {"when": "...", "rule": "..."}, '
        '"trust_level": "agent_inferred", "anchors": [{"path": "src/x.py", "start_line": 5, "end_line": 12, "rel": "applies_to"}]}], '
        '"feedback": [{"memory_id": "mem_...", "signal": "helpful"}]}\n'
        "```\n"
        "If there is no task_summary worth recording, set task_summary to null. If no lessons, set items to [].\n\n"
        "TaskEvidencePackage JSON:\n```json\n"
        f"{ev_json}\n```\n"
    )


_ITEM_BODY_FIELDS = (
    "when",
    "symptom",
    "rule",
    "steps",
    "why",
    "dont",
    "verify",
    "not_applicable_when",
    "statement",
    "rationale",
    "alternatives_rejected",
)
_ANCHOR_SPEC_KEYS = ("path", "start_line", "end_line", "rel")


def _coerce_str_list(value: Any) -> Any:
    """Accept a single string where a string[] field was expected; leave bad types for validation."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    if isinstance(value, list):
        return [x if isinstance(x, str) else str(x) for x in value]
    return value


def _normalize_task_summary(ts: dict[str, Any]) -> dict[str, Any]:
    body = ts["body"]
    anchors = ts.get("anchors")
    if anchors is not None and not isinstance(anchors, list):
        anchors = [anchors] if isinstance(anchors, (dict, str)) else []
        ts = dict(ts)
        ts["anchors"] = anchors
    if not isinstance(body, dict):
        return normalize_body("task_summary", body)

    ts = dict(ts)
    body = dict(body)
    body["constraints"] = _coerce_str_list(body.get("constraints"))

    anchor_list = list(anchors or [])
    seen = {
        (a.get("path"), a.get("start_line"), a.get("end_line"), a.get("rel"))
        for a in anchor_list
        if isinstance(a, dict)
    }
    ce = body.get("code_evidence")
    if isinstance(ce, dict):
        ce = [ce]
    if isinstance(ce, list):
        ce_strings: list[str] = []
        for item in ce:
            if isinstance(item, dict) and item.get("path"):
                path = str(item["path"])
                start, end = item.get("start_line"), item.get("end_line")
                label = f"{path}:{start}-{end}" if start is not None and end is not None else path
                ce_strings.append(label)
                key = (item.get("path"), start, end, item.get("rel"))
                if key not in seen:
                    anchor_list.append({k: item[k] for k in _ANCHOR_SPEC_KEYS if k in item})
                    seen.add(key)
            else:
                ce_strings.append(str(item))
        body["code_evidence"] = ce_strings
    ts["anchors"] = anchor_list
    ts["body"] = normalize_body("task_summary", body)
    return ts


def _normalize_item_body(kind: str, it: dict[str, Any]) -> dict[str, Any]:
    raw_body = it.get("body")
    if raw_body is not None and not isinstance(raw_body, dict):
        return normalize_body(kind, raw_body)
    # Merge any flat body fields placed on the item itself; explicit body keys win.
    body = {k: it[k] for k in _ITEM_BODY_FIELDS if k in it}
    body.update(raw_body or {})
    if kind in ("decision", "fact"):
        # LLMs often apply the lesson template (rule/why) to decisions/facts.
        if not str(body.get("statement") or "").strip():
            rule = body.get("rule")
            if isinstance(rule, str) and rule.strip():
                body["statement"] = rule
        if kind == "decision" and not str(body.get("rationale") or "").strip():
            why = body.get("why")
            if isinstance(why, str) and why.strip():
                body["rationale"] = why
        body["alternatives_rejected"] = _coerce_str_list(body.get("alternatives_rejected"))
    elif kind in ("lesson", "experience", "pitfall"):
        body["steps"] = _coerce_str_list(body.get("steps"))
    return normalize_body(kind, body)


def parse_distill_bundle(text: str) -> dict[str, Any]:
    """Extract and schema-validate a repomem-distill-v1 JSON bundle from LLM output."""
    if not isinstance(text, str) or not text.strip():
        raise ValidationError("Empty /distill response: no repomem-distill-v1 JSON block found")
    raw_json: str | None = None
    m = _FENCE_RE.search(text)
    if m:
        raw_json = m.group(1).strip()
    else:
        t = _TAG_RE.search(text)
        if t:
            raw_json = t.group(1).strip()
        else:
            stripped = text.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                raw_json = stripped
            else:
                raise ValidationError("No fenced repomem-distill-v1 block found in agent output")
    try:
        bundle = orjson.loads(raw_json)
    except Exception as exc:
        raise ValidationError(f"Malformed JSON in repomem-distill-v1 bundle: {exc}") from exc
    if not isinstance(bundle, dict):
        raise ValidationError("Distill bundle must be a JSON object")

    sv = bundle.get("schema_version", 1)
    if type(sv) is not int or sv != 1:
        raise ValidationError(f"Unsupported distill bundle schema_version: {sv}")
    bundle["schema_version"] = 1

    ts = bundle.get("task_summary")
    if ts is not None:
        if not isinstance(ts, dict):
            raise ValidationError("task_summary must be an object or null")
        if "body" not in ts:
            # Allow flat summary object -> wrap summary fields into body.
            body_keys = {k: ts.pop(k) for k in list(ts.keys()) if k not in ("title", "anchors", "trust_level", "trigger_text", "lifecycle")}
            ts["body"] = body_keys
        ts = _normalize_task_summary(ts)
        if "title" not in ts or not str(ts["title"]).strip():
            ts["title"] = f"Task summary: {str(ts['body']['goal'])[:80]}"
        bundle["task_summary"] = ts

    items = bundle.get("items", [])
    if items is None:
        items = []
    if not isinstance(items, list):
        raise ValidationError("bundle.items must be a list")
    norm_items: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            raise ValidationError(f"items[{idx}] must be a JSON object")
        action = str(it.get("action") or "ADD").upper()
        if action not in CURATOR_ACTIONS:
            raise ValidationError(f"items[{idx}] has invalid Curator action {action!r}")
        it = dict(it)
        it["action"] = action
        if action in ("PATCH_DELTA", "SUPERSEDE", "LINK_ONLY"):
            if not it.get("target_memory_id"):
                raise ValidationError(f"items[{idx}] action {action} requires target_memory_id")
        if action in ("PATCH_DELTA", "SUPERSEDE"):
            if type(it.get("base_version")) is not int or it["base_version"] < 1:
                raise ValidationError(f"items[{idx}] {action} requires integer base_version")
        if action == "PATCH_DELTA":
            if not isinstance(it.get("changes") or it.get("body_patch"), dict) or not (it.get("changes") or it.get("body_patch")):
                raise ValidationError(f"items[{idx}] PATCH_DELTA requires non-empty changes")
            for patch in ((it.get("changes") or {}).get("body"), it.get("body_patch")):
                if patch is not None and (not isinstance(patch, dict) or "_replace" in patch):
                    raise ValidationError(f"items[{idx}] PATCH_DELTA requires a body field delta")
        elif action in ("ADD", "SUPERSEDE"):
            kind = str(it.get("kind") or "lesson")
            if kind not in ("task_summary", "lesson", "experience", "pitfall", "decision", "fact"):
                raise ValidationError(f"items[{idx}] invalid kind {kind!r}")
            it["kind"] = kind
            it["body"] = _normalize_item_body(kind, it)
            if not str(it.get("title") or "").strip():
                raise ValidationError(f"items[{idx}] requires non-empty title")
        anchors = it.get("anchors")
        if anchors is not None and not isinstance(anchors, list):
            it["anchors"] = [anchors] if isinstance(anchors, (dict, str)) else []
        norm_items.append(it)
    bundle["items"] = norm_items

    fb = bundle.get("feedback", []) or []
    if not isinstance(fb, list):
        raise ValidationError("bundle.feedback must be a list")
    bundle["feedback"] = fb
    return bundle


def _item_promotable(item: dict[str, Any]) -> bool:
    if str(item.get("trust_level") or "agent_inferred") != "test_verified":
        return False
    for a in item.get("anchors") or []:
        if not isinstance(a, dict):
            continue
        rel = str(a.get("rel") or "applies_to")
        if a.get("path") and rel in ("applies_to", "tested_by"):
            return True
    return False


class _NativeServiceTx:
    """Whole-bundle transaction context for the C++ engine backend."""

    def __init__(self, service: RepomemService) -> None:
        self._service = service

    def __enter__(self) -> "_NativeServiceTx":
        self._service._call("tx_begin", {})
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Literal[False]:
        if exc_type is None:
            self._service._call("tx_commit", {})
        else:
            try:
                self._service._call("tx_rollback", {})
            except Exception:
                pass
        return False


def _native_service_tx(service: RepomemService) -> _NativeServiceTx:
    return _NativeServiceTx(service)


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any, default: float = 0.5) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, f))


def _worktree_line_count(root: Any, norm_path: str) -> int | None:
    """Best-effort worktree line count: None if missing/unreadable, 0 for binary files."""
    try:
        root_p = Path(str(root)).resolve()
        fp = (root_p / Path(*norm_path.split("/"))).resolve()
        fp.relative_to(root_p)
        if not fp.is_file():
            return None
        data = fp.read_bytes()
    except Exception:
        return None
    if b"\x00" in data[:8192]:
        return 0
    return len(memory_compat().split_lines(data.decode("utf-8", errors="replace")))


def _distill_anchors(
    service: RepomemService,
    raw_anchors: Any,
    *,
    default_rel: str,
    warnings: list[str],
) -> list[dict[str, Any]]:
    """Relax anchor specs for /distill: only drop non-repo paths, degrade bad spans to file anchors."""
    mc = memory_compat()
    out: list[dict[str, Any]] = []
    for raw in raw_anchors or []:
        if isinstance(raw, str):
            raw = {"path": raw}
        if not isinstance(raw, dict):
            continue
        raw_path = str(raw.get("path") or "").strip()
        if not raw_path:
            continue
        p = raw_path.replace("\\", "/")
        try:
            root_str = str(service.info.root).replace("\\", "/").rstrip("/")
            if p.lower().startswith(root_str.lower() + "/"):
                p = p[len(root_str) + 1:]
            norm_p = normalize_repo_path(p)
        except Exception:
            warnings.append(f"Skipped anchor with non-repository path: {raw_path}")
            continue

        rel = str(raw.get("rel") or default_rel)
        if rel not in mc.ANCHOR_RELS:
            rel = default_rel
        clean: dict[str, Any] = {"path": norm_p, "rel": rel}

        s_l = _safe_int(raw.get("start_line"))
        e_l = _safe_int(raw.get("end_line"))
        if s_l is not None and e_l is not None and 1 <= s_l <= e_l:
            n_lines = _worktree_line_count(service.info.root, norm_p)
            if n_lines is not None and s_l <= n_lines:
                clean["start_line"] = s_l
                clean["end_line"] = min(e_l, n_lines)
        if "start_line" not in clean:
            # Binary files (.uasset), missing files, and out-of-range spans -> whole-file anchor.
            clean["kind"] = "file"
        out.append(clean)
    return out


def apply_distill_bundle(
    service: RepomemService,
    bundle: dict[str, Any],
    opts: DistillOptions,
    *,
    session_id: str = "session",
    evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate then apply Curator delta actions with policy and idempotency enforcement."""
    # Re-validate structurally so direct callers cannot inject malformed bundles.
    validated = parse_distill_bundle(orjson.dumps(bundle).decode("utf-8"))
    base_rev_id = str((evidence or {}).get("base_rev_id") or "unknown-base")
    result_rev_id = str((evidence or {}).get("result_rev_id") or "unknown-target")
    idem_root = f"distill:{session_id}:{base_rev_id}:{result_rev_id}"

    plan: list[dict[str, Any]] = []
    for i, it in enumerate(validated["items"]):
        plan.append({"index": i, "action": it["action"], "title": it.get("title"), "target": it.get("target_memory_id")})
    ts = validated.get("task_summary")
    if ts is not None:
        plan.insert(0, {"action": "TASK_SUMMARY", "title": ts["title"]})
    if opts.dry_run:
        return {"dry_run": True, "plan": plan, "writes_applied": 0}

    created: list[str] = []
    patched: list[str] = []
    superseded: list[str] = []
    linked: list[str] = []
    skipped: list[dict[str, Any]] = []
    warnings: list[str] = []

    tx_cm: Any
    if service.store is not None:
        tx_cm = service.store.tx()
    else:
        tx_cm = _native_service_tx(service)

    with tx_cm:
        if ts is not None:
            ts_anchors = _distill_anchors(
                service, ts.get("anchors"), default_rel="evidence_at", warnings=warnings
            )
            ts_life = (
                "active"
                if (opts.lifecycle_mode == "active" and _item_promotable({**ts, "anchors": ts_anchors}))
                else "draft"
            )
            ts_trust = str(ts.get("trust_level") or "agent_inferred")
            if ts_trust not in ("test_verified", "agent_inferred", "untrusted_import"):
                ts_trust = "agent_inferred"
            ts_res = service.add(
                kind="task_summary",
                title=str(ts["title"]),
                body=ts["body"],
                trust_level=ts_trust,
                lifecycle=ts_life,
                anchors=ts_anchors,
                idempotency_key=f"{idem_root}:task_summary",
                actor="agent:distill",
                reason="distill task_summary",
            )
            mid_ts = str(ts_res["memory"]["id"])
            created.append(mid_ts)
            warnings.extend(ts_res.get("warnings") or [])

        for idx, it in enumerate(validated["items"]):
            action = it["action"]
            ikey = f"{idem_root}:item:{idx}"
            if action == "SKIP":
                skipped.append({"index": idx, "title": it.get("title"), "reason": it.get("reason") or "Curator SKIP"})
                continue

            item_anchors = _distill_anchors(
                service, it.get("anchors"), default_rel="applies_to", warnings=warnings
            )
            life = (
                "active"
                if (opts.lifecycle_mode == "active" and _item_promotable({**it, "anchors": item_anchors}))
                else "draft"
            )
            trust = str(it.get("trust_level") or "agent_inferred")
            if trust not in ("test_verified", "agent_inferred", "untrusted_import", "human_verified"):
                trust = "agent_inferred"
            if trust == "human_verified":
                trust = "agent_inferred"

            if action == "ADD":
                res = service.add(
                    kind=str(it["kind"]),
                    title=str(it["title"]),
                    trigger_text=str(it.get("trigger_text") or ""),
                    body=it["body"],
                    keywords=_coerce_str_list(it.get("keywords")),
                    scope=it.get("scope") if isinstance(it.get("scope"), dict) else {},
                    lifecycle=life,
                    trust_level=trust,
                    importance=_safe_float(it.get("importance", 0.5)),
                    branch_scope=str(it.get("branch_scope") or "*"),
                    anchors=item_anchors,
                    idempotency_key=ikey,
                    actor="agent:distill",
                    reason="distill ADD",
                    dedupe="off",
                )
                created.append(str(res["memory"]["id"]))
                warnings.extend(res.get("warnings") or [])
            elif action == "PATCH_DELTA":
                tgt = str(it["target_memory_id"])
                ch = it.get("changes")
                if not isinstance(ch, dict):
                    ch = {}
                if "body" not in ch and "body_patch" in it:
                    ch = {**ch, "body": it["body_patch"]}
                res = service.patch(
                    tgt,
                    base_version=int(it["base_version"]),
                    changes=ch,
                    actor="agent:distill",
                    reason="distill PATCH_DELTA",
                    idempotency_key=ikey,
                )
                patched.append(tgt)
                cur_v = int(res["version"])
                for ai, a in enumerate(item_anchors):
                    a_spec = {k: v for k, v in a.items() if k != "rel"}
                    rel = a["rel"]
                    try:
                        lres = service.link(
                            tgt,
                            anchor=a_spec,
                            rel=rel,
                            base_version=cur_v,
                            actor="agent:distill",
                            idempotency_key=f"{ikey}:anchor:{ai}:{rel}:{a_spec.get('path')}:{a_spec.get('start_line')}",
                        )
                        # The audit result on replay is a compact link receipt.
                        if lres.get("linked"):
                            cur_v += 1
                    except (NotFoundError, ValidationError) as link_exc:
                        warnings.append(f"Skipped anchor link on {tgt} ({a_spec.get('path')}): {link_exc}")
            elif action == "SUPERSEDE":
                tgt = str(it["target_memory_id"])
                nm = {
                    "kind": str(it.get("kind") or "lesson"),
                    "title": str(it.get("title") or "Superseding lesson"),
                    "body": it.get("body") or {},
                    "trust_level": trust,
                    "lifecycle": life,
                    "anchors": item_anchors,
                }
                if it.get("keywords") is not None:
                    nm["keywords"] = _coerce_str_list(it.get("keywords"))
                res = service.supersede(
                    tgt,
                    base_version=int(it["base_version"]),
                    new_memory=nm,
                    actor="agent:distill",
                    reason="distill SUPERSEDE",
                    idempotency_key=ikey,
                )
                superseded.append(tgt)
                created.append(str(res["new_memory"]["id"]))
            elif action == "LINK_ONLY":
                tgt = str(it["target_memory_id"])
                lk = it.get("link") if isinstance(it.get("link"), dict) else {}
                if lk.get("dst_id"):
                    link_rel = str(lk.get("rel") or "related")
                    if link_rel not in memory_compat().LINK_RELS:
                        link_rel = "related"
                    try:
                        service.link(
                            tgt,
                            dst_id=str(lk["dst_id"]),
                            rel=link_rel,
                            actor="agent:distill",
                            idempotency_key=f"{ikey}:mmlink",
                        )
                    except (NotFoundError, ValidationError) as link_exc:
                        warnings.append(f"Skipped memory link {tgt} -> {lk['dst_id']}: {link_exc}")
                for ai, a in enumerate(item_anchors):
                    a_spec = {k: v for k, v in a.items() if k != "rel"}
                    rel = a["rel"]
                    try:
                        service.link(
                            tgt,
                            anchor=a_spec,
                            rel=rel,
                            actor="agent:distill",
                            idempotency_key=f"{ikey}:anchor:{ai}:{rel}:{a_spec.get('path')}:{a_spec.get('start_line')}",
                        )
                    except (NotFoundError, ValidationError) as link_exc:
                        warnings.append(f"Skipped anchor link on {tgt} ({a_spec.get('path')}): {link_exc}")
                linked.append(tgt)

        for f in validated["feedback"]:
            if not isinstance(f, dict):
                continue
            mid_f = str(f.get("memory_id") or "")
            sig = str(f.get("signal") or "")
            if mid_f and sig in ("helpful", "misleading", "irrelevant", "test_failed"):
                with contextlib.suppress(NotFoundError):
                    service.feedback(mid_f, sig, task_id=idem_root, actor="agent:distill")

    return {
        "dry_run": False,
        "task_summary_id": created[0] if ts is not None and created else None,
        "created": created,
        "patched": patched,
        "superseded": superseded,
        "linked": linked,
        "skipped": skipped,
        "warnings": warnings,
        "counts": {
            "created": len(created),
            "patched": len(patched),
            "superseded": len(superseded),
            "linked": len(linked),
            "skipped": len(skipped),
        },
    }


# ---------------------------------------------------------------------------
# Zero-LLM heuristic draft distillation from WorkingState
# ---------------------------------------------------------------------------


def _ws_mapping(working_state: Any) -> dict[str, Any]:
    if working_state is None:
        return {}
    if isinstance(working_state, Mapping):
        return dict(working_state)
    for meth_name in ("to_dict", "snapshot"):
        meth = getattr(working_state, meth_name, None)
        if callable(meth):
            try:
                val = meth()
                if isinstance(val, Mapping):
                    return dict(val)
            except Exception:
                continue
    out: dict[str, Any] = {}
    for key in (
        "goal",
        "changed_files",
        "checks",
        "decisions_and_rejections",
        "session_id",
    ):
        if hasattr(working_state, key):
            out[key] = getattr(working_state, key)
    return out


def _ws_clean(value: Any, max_chars: int) -> str:
    text = redact_secrets(" ".join(str(value or "").split())).strip()
    if len(text) > max_chars:
        return text[: max(1, max_chars - 1)].rstrip() + "…"
    return text


def _ws_norm_title(title: Any) -> str:
    return " ".join(str(title or "").split()).strip().lower()


def _ws_check_passed(check: Any) -> bool:
    if not isinstance(check, Mapping):
        return False
    ec = check.get("exit_code")
    if isinstance(ec, int) and not isinstance(ec, bool) and ec == 0:
        return True
    return check.get("passed") is True


def _ws_repo_rel_path(raw: Any, root: Path) -> str | None:
    try:
        s = str(raw or "").strip().replace("\\", "/")
        if not s:
            return None
        p = Path(s)
        root_res = root.resolve()
        if p.is_absolute():
            try:
                s = p.resolve().relative_to(root_res).as_posix()
            except ValueError:
                return None
        norm = normalize_repo_path(s)
        return norm or None
    except Exception:
        return None


def distill_working_state_drafts(
    work_dir: Path | str,
    working_state: Any,
    *,
    session_id: str | None = None,
    max_drafts: int = 5,
) -> list[str]:
    """Zero-LLM heuristic extraction of RepoMem ``draft`` candidates.

    Reads ``changed_files``, ``checks``, ``decisions_and_rejections`` and ``goal``
    from either a ``WorkingStateStore`` (or snapshot object) or a plain dict.

    * Never calls an LLM and never writes ``lifecycle='active'`` directly.
    * ``trust_level='test_verified'`` only when a recorded verification check has
      ``exit_code == 0`` (or ``passed is True``); otherwise ``'agent_inferred'``.
    * Anchors bind repo-relative ``changed_files`` that exist on disk.
    * Deduplicates against existing ``active``/``draft`` titles / summary hashes
      (and deterministic idempotency keys) so repeat calls do not spam.
    * Never creates a RepoMem DB unless concrete drafts are produced.
    """
    max_n = max(0, int(max_drafts))
    if max_n == 0 or working_state is None:
        return []
    created_ids: list[str] = []
    try:
        from .store import Store

        try:
            info = probe_git_repo(work_dir)
        except Exception:
            return []
        env_db = os.environ.get("KIMIX_REPOMEM_DB")
        db_path = Path(env_db) if env_db else (
            Path(info.db_path) if info.db_path is not None else info.git_common_dir / "repomem" / "memory.db"
        )
        try:
            db_exists = db_path.is_file() and db_path.stat().st_size > 0
        except OSError:
            db_exists = False

        data = _ws_mapping(working_state)
        root = Path(info.root)

        # 1. Changed files (dict mapping or sequence of strings / {path} objects).
        cf = data.get("changed_files")
        raw_cf_items: list[tuple[Any, dict[str, Any]]] = []
        if isinstance(cf, Mapping):
            for k, v in cf.items():
                raw_cf_items.append((k, dict(v) if isinstance(v, Mapping) else {}))
        elif isinstance(cf, (list, tuple, set)):
            for item in cf:
                if isinstance(item, Mapping):
                    raw_cf_items.append((item.get("path") or item.get("file") or "", dict(item)))
                else:
                    raw_cf_items.append((item, {}))
        raw_cf_items.sort(key=lambda kv: str(kv[0] or ""))

        existing_changed: list[str] = []
        reasons: list[str] = []
        entry_by_path: dict[str, dict[str, Any]] = {}
        for raw_p, entry in raw_cf_items:
            norm = _ws_repo_rel_path(raw_p, root)
            if not norm or norm in entry_by_path:
                continue
            try:
                fp = (root / Path(*norm.split("/"))).resolve()
                fp.relative_to(root.resolve())
                if not fp.is_file():
                    continue
            except Exception:
                continue
            entry_by_path[norm] = entry
            existing_changed.append(norm)
            rsn = _ws_clean(entry.get("reason"), 200)
            if rsn and rsn not in reasons:
                reasons.append(rsn)

        # 2. Verification checks.
        raw_checks = data.get("checks")
        checks_list = list(raw_checks) if isinstance(raw_checks, (list, tuple)) else []
        passing_checks = [c for c in checks_list if _ws_check_passed(c)]
        trust_level = "test_verified" if passing_checks else "agent_inferred"
        passed_cmds = [
            _ws_clean(c.get("cmd") or c.get("command") or "verification check", 160)
            for c in passing_checks[:5]
        ]
        goal = _ws_clean(data.get("goal"), 300)

        # 3. Decision / rejection candidates.
        raw_decisions = data.get("decisions_and_rejections")
        decisions_list = (
            list(raw_decisions) if isinstance(raw_decisions, (list, tuple, set)) else []
        )
        decision_candidates: list[dict[str, Any]] = []
        for item in decisions_list:
            if isinstance(item, Mapping):
                text = _ws_clean(item.get("text") or item.get("statement") or "", 300)
                dkind = str(item.get("kind") or "decision").strip().lower()
                status = str(item.get("status") or "active").strip().lower()
                rationale = _ws_clean(item.get("reason") or goal, 300)
            else:
                text = _ws_clean(item, 300)
                dkind = "decision"
                status = "active"
                rationale = _ws_clean(goal, 300)
            if not text or status in ("archived", "superseded", "dismissed"):
                continue
            is_rejected = dkind == "rejected" or text.lower().startswith("rejected")
            decision_candidates.append(
                {
                    "kind": "decision",
                    "title": _ws_clean(text, 140),
                    "body": {
                        "statement": text,
                        "rationale": rationale,
                        "alternatives_rejected": [text] if is_rejected else [],
                    },
                    "anchors": [
                        {"kind": "file", "path": p, "rel": "applies_to"}
                        for p in existing_changed[:5]
                    ],
                }
            )

        candidates: list[dict[str, Any]] = []
        if existing_changed:
            goal_text = goal or _ws_clean(f"Update {', '.join(existing_changed[:3])}", 200)
            title = _ws_clean(f"Working state: {goal_text}", 140)
            approach = _ws_clean("; ".join(reasons[:5]) or goal_text, 300)
            candidates.append(
                {
                    "kind": "task_summary",
                    "title": title,
                    "body": {
                        "goal": goal_text,
                        "constraints": [],
                        "approach": approach,
                        "final_change_summary": _ws_clean(
                            f"Changed files: {', '.join(existing_changed[:12])}", 400
                        ),
                        "failed_attempts": [],
                        "verification": passed_cmds,
                        "code_evidence": [f"{p}:1" for p in existing_changed[:6]],
                    },
                    "anchors": [
                        {"kind": "file", "path": p, "rel": "applies_to"}
                        for p in existing_changed[:6]
                    ],
                }
            )
        candidates.extend(decision_candidates)

        if not candidates:
            return []
        # Only create a fresh DB when we have concrete files/decisions to save.
        if not db_exists and not (existing_changed or decision_candidates):
            return []

        eff_session_id = str(session_id or data.get("session_id") or "").strip()
        with open_repomem(info.root, db_path=db_path) as svc:
            @contextlib.contextmanager
            def _read_store() -> Any:
                if svc.store is not None:
                    yield svc.store
                else:
                    tmp = Store(svc.info.db_path or db_path)
                    try:
                        yield tmp
                    finally:
                        tmp.close()

            with _read_store() as st:
                existing_rows = list(
                    st.conn.execute(
                        "SELECT title, body_json FROM memories "
                        "WHERE lifecycle IN ('active', 'draft')"
                    ).fetchall()
                )
            existing_titles = {_ws_norm_title(r[0]) for r in existing_rows}
            existing_hashes: set[str] = set()
            for t_raw, bj_raw in existing_rows:
                try:
                    body_obj = orjson.loads(bj_raw) if bj_raw else {}
                except Exception:
                    body_obj = {}
                h = xxhash.xxh64_hexdigest(
                    canonical_json({"title": _ws_norm_title(t_raw), "body": body_obj}).encode("utf-8")
                )
                existing_hashes.add(h)

            for cand in candidates:
                if len(created_ids) >= max_n:
                    break
                nt = _ws_norm_title(cand["title"])
                if not nt:
                    continue
                digest = xxhash.xxh64_hexdigest(
                    canonical_json({"title": nt, "body": cand["body"]}).encode("utf-8")
                )
                if nt in existing_titles or digest in existing_hashes:
                    continue
                ikey = f"heuristic-draft:{digest}"
                scope = {"source": "heuristic_distill", "summary_hash": digest}
                if eff_session_id:
                    scope["session_id"] = _ws_clean(eff_session_id, 120)
                try:
                    res = svc.add(
                        kind=str(cand["kind"]),
                        title=str(cand["title"]),
                        trigger_text=str(cand["title"]),
                        body=dict(cand["body"]),
                        keywords=["working-state", "heuristic-draft"],
                        scope=scope,
                        lifecycle="draft",
                        trust_level=trust_level,
                        importance=0.55,
                        branch_scope="*",
                        anchors=list(cand["anchors"]),
                        idempotency_key=ikey,
                        actor="agent:distill",
                        reason="heuristic working-state draft distillation",
                        dedupe="off",
                    )
                except Exception:
                    continue
                if not isinstance(res, Mapping) or res.get("created") is False:
                    existing_titles.add(nt)
                    existing_hashes.add(digest)
                    continue
                mem = res.get("memory") or {}
                if str(mem.get("lifecycle")) != "draft":
                    continue
                mid = str(mem.get("id") or "")
                if mid:
                    created_ids.append(mid)
                    existing_titles.add(nt)
                    existing_hashes.add(digest)
            return created_ids
    except Exception:
        return created_ids


def extract_last_assistant_text(session: Any) -> str:
    """Best-effort extraction of the last assistant message text from session history."""
    try:
        from kimix.utils import session_history

        hist = session_history(session)
        for msg in reversed(list(hist)):
            role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            if role is not None and str(role) != "assistant":
                continue
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            if isinstance(content, str) and content.strip():
                return content
            if isinstance(content, list):
                texts: list[str] = []
                for part in content:
                    if isinstance(part, str):
                        texts.append(part)
                    elif isinstance(part, dict) and isinstance(part.get("text"), str):
                        texts.append(part["text"])
                    elif hasattr(part, "text") and isinstance(part.text, str):
                        texts.append(part.text)
                joined = "".join(texts)
                if joined.strip():
                    return joined
            for attr in ("text", "content_text"):
                v = getattr(msg, attr, None)
                if isinstance(v, str) and v.strip():
                    return v
    except Exception:
        pass
    return ""


__all__ = [
    "DistillOptions",
    "parse_distill_args",
    "extract_last_assistant_text",
    "build_evidence_package",
    "build_distill_prompt",
    "parse_distill_bundle",
    "apply_distill_bundle",
    "distill_working_state_drafts",
    "open_repomem",
    "probe_git_repo",
]
