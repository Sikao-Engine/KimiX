"""Read-only anti-rot impact evaluation (H0..H4) and upper-layer disposition."""

from __future__ import annotations

from typing import Any

import orjson

from .constants import HINT_LEVELS, IMPACT_ACTIONS
from .errors import RepomemError, ValidationError
from .git_env import (
    changed_files_at_snapshots,
    changed_files_between,
    file_text_at_snapshot,
    snapshot_for_rev,
)
from .models import GitRepoInfo
from .native_bridge import memory_shim
from .paths import path_glob_match
from .projection import (
    memory_has_negative_signal,
    project_anchor,
    watched_freshness_for_anchor,
)
from .store import ANCHOR_COLS, Store, new_id, now_iso
from .structure import StructureAdapter

_HINT_ORDER = {
    "H4_CONTRADICTED": 0,
    "H3_MISSING": 1,
    "H2_MODIFIED": 2,
    "H0_RELOCATED": 3,
    "H1_CONTEXT": 4,
}


def _anchor_texts_for_hunks(
    info: GitRepoInfo,
    store: Store,
    base_snap: dict[str, Any],
    target_snap: dict[str, Any],
    rel_path: str,
    cache: dict[str, tuple[str | None, str | None]],
) -> tuple[str | None, str | None]:
    if rel_path in cache:
        return cache[rel_path]
    old_t = file_text_at_snapshot(info, base_snap, rel_path, store)
    new_t = file_text_at_snapshot(info, target_snap, rel_path, store)
    cache[rel_path] = (old_t, new_t)
    return old_t, new_t


def _hunk_lines(hunks: list[dict[str, int]], path: str, cap_chars: int = 3000) -> str:
    parts = [f"--- {path}", f"+++ {path}"]
    for h in hunks[:20]:
        os_, ol, ns, nl = h["old_start"], h["old_len"], h["new_start"], h["new_len"]
        parts.append(f"@@ -{os_},{ol} +{ns},{nl} @@")
    text = "\n".join(parts)
    return text if len(text) <= cap_chars else text[:cap_chars]


def evaluate_code_change(
    store: Store,
    info: GitRepoInfo,
    *,
    base: str,
    target: str = "worktree",
    policy: dict[str, Any] | None = None,
    persist_inbox: bool = False,
    adapter: StructureAdapter | None = None,
) -> dict[str, Any]:
    """Read-only impact analysis. Never mutates anchors.bound_* or verified_rev_id."""
    policy = dict(policy or {})
    relations = [str(r) for r in policy.get("relations", ["applies_to", "tested_by"])]
    strengths = [str(s) for s in policy.get("strengths", ["explicit", "symbol"])]
    lifecycles = [str(lc) for lc in policy.get("lifecycles", ["active"])]
    include_indirect = bool(policy.get("include_indirect", False))
    if include_indirect and "counterexample" not in relations:
        relations.append("counterexample")

    base_snap = snapshot_for_rev(info, base, store)
    target_snap = snapshot_for_rev(info, target, store)
    if base_snap["kind"] == "worktree" or target.strip().startswith("ws:"):
        files = changed_files_at_snapshots(info, base_snap, target_snap, store)
    else:
        files = changed_files_between(info, base_snap["snapshot_id"], target_snap.get("commit_sha") or "worktree")

    changed_paths = {str(f["path"]) for f in files}
    for f in files:
        if f.get("old_path"):
            changed_paths.add(str(f["old_path"]))
    status_by_path = {str(f["path"]): str(f["status"]) for f in files}
    file_cache: dict[str, tuple[str | None, str | None]] = {}
    hunks_by_path: dict[str, list[dict[str, int]]] = {}

    # Observation-based secondary lookup (anchors projected onto a changed path).
    obs_extra_ids: set[str] = set()
    for p in changed_paths:
        for (aid,) in store.conn.execute(
            "SELECT DISTINCT anchor_id FROM anchor_observations WHERE path = ?", (p,)
        ).fetchall():
            obs_extra_ids.add(str(aid))

    # Fetch candidate (memory, anchor) links.
    life_ph = ",".join("?" for _ in lifecycles) or "NULL"
    rel_ph = ",".join("?" for _ in relations) or "NULL"
    str_ph = ",".join("?" for _ in strengths) or "NULL"
    sql = (
        f"SELECT {', '.join('m.' + c for c in ('id','kind','title','version','lifecycle','body_json','created_at','last_verified_at'))}, "
        f"a.{', a.'.join(ANCHOR_COLS)}, l.rel, l.role, l.strength, l.weight "
        "FROM memory_anchors l "
        "JOIN memories m ON m.id = l.memory_id "
        "JOIN anchors a ON a.id = l.anchor_id "
        f"WHERE m.lifecycle IN ({life_ph}) AND l.rel IN ({rel_ph}) AND l.strength IN ({str_ph}) "
        "ORDER BY m.id, a.id, l.rel"
    )
    rows = store.conn.execute(sql, lifecycles + relations + strengths).fetchall()

    m_cols = ("memory_id", "kind", "title", "memory_version", "lifecycle", "body_json", "m_created_at", "last_verified_at")
    candidates: list[dict[str, Any]] = []
    hint_counts = {h: 0 for h in HINT_LEVELS}
    neg_cache: dict[str, bool] = {}

    for r in rows:
        m_vals = r[:8]
        a_start_idx = 8
        a_vals = r[a_start_idx : a_start_idx + len(ANCHOR_COLS)]
        tail = r[a_start_idx + len(ANCHOR_COLS) :]
        md = dict(zip(m_cols, m_vals))
        ad = dict(zip(ANCHOR_COLS, a_vals))
        rel, role, strength, weight = tail

        apath = ad.get("path")
        aid = str(ad["id"])
        relevant = False
        if apath and apath in changed_paths:
            relevant = True
        elif ad["kind"] == "path_glob" and apath and any(path_glob_match(str(apath), cp) for cp in changed_paths):
            relevant = True
        elif aid in obs_extra_ids:
            relevant = True
        if not relevant:
            continue

        # Project anchor to target (writes only observation cache).
        obs = project_anchor(ad, target_snap, info=info, store=store, adapter=adapter, conn=store.conn)
        mstate = str(obs["match_state"])

        s_l = ad.get("start_line")
        e_l = ad.get("end_line")
        overlap_lines = 0
        overlap_ratio = 0.0
        old_t, new_t = (None, None)
        if apath:
            lookup_p = str(obs.get("path") or apath)
            old_t, new_t = _anchor_texts_for_hunks(info, store, base_snap, target_snap, lookup_p, file_cache)
            # For overlap with change hunks use base old text at anchor path when different path rename.
            if old_t is not None and new_t is not None and s_l is not None and e_l is not None and ad["kind"] != "file":
                hunks = diff_hunks_cached(lookup_p, old_t, new_t, hunks_by_path)
                a_s, a_e = int(s_l), int(e_l)
                for h in hunks:
                    os_, ol = int(h["old_start"]), int(h["old_len"])
                    if ol <= 0:
                        continue
                    lo, hi = max(a_s, os_), min(a_e, os_ + ol - 1)
                    if hi >= lo:
                        overlap_lines += hi - lo + 1
        span_len = (int(e_l) - int(s_l) + 1) if (s_l is not None and e_l is not None) else 0
        overlap_ratio = (overlap_lines / span_len) if span_len > 0 else 0.0

        bound_nh = ad.get("bound_norm_hash")
        obs_nh = obs.get("norm_hash")
        norm_hash_changed = bool(bound_nh and obs_nh and bound_nh != obs_nh) or mstate in ("modified", "partial")
        sig_hash_changed = False
        if ad.get("bound_sig_hash") is not None:
            sig_hash_changed = bool(ad.get("bound_sig_hash") != obs.get("sig_hash"))

        symbol_missing = False
        if ad.get("symbol_key") and adapter is not None:
            symbol_missing = adapter.resolve_symbol(str(ad["symbol_key"]), str(target_snap["snapshot_id"])) is None

        file_deleted = bool(
            (apath and status_by_path.get(str(apath)) == "D") or (mstate == "deleted" and new_t is None)
        )
        moved = None
        if mstate == "moved_candidate" and obs.get("candidate_path"):
            moved = {
                "path": obs.get("candidate_path"),
                "start_line": obs.get("candidate_start_line"),
                "end_line": obs.get("candidate_end_line"),
            }

        mid = str(md["memory_id"])
        if mid not in neg_cache:
            neg_cache[mid] = memory_has_negative_signal(
                store.conn, mid, md.get("last_verified_at") or md.get("m_created_at")
            )
        feedback_signals = bool(neg_cache[mid])

        watched_changed = (
            sig_hash_changed if ad.get("watch_scope") == "signature" and ad.get("bound_sig_hash") else norm_hash_changed
        )
        if feedback_signals:
            hint = "H4_CONTRADICTED"
        elif file_deleted or mstate in ("deleted", "moved_candidate", "ambiguous") or symbol_missing:
            hint = "H3_MISSING"
        elif watched_changed:
            hint = "H2_MODIFIED"
        elif mstate == "shifted" or (obs.get("path") and obs.get("path") != apath):
            hint = "H0_RELOCATED"
        else:
            hint = "H1_CONTEXT"

        if file_deleted or symbol_missing or mstate in ("deleted", "moved_candidate", "ambiguous"):
            fresh = "broken"
        elif mstate in ("modified", "partial") or watched_changed:
            fresh = "drifted"
        elif feedback_signals:
            fresh = "drifted"
        else:
            fresh = "fresh"
        _ = watched_freshness_for_anchor

        diff_excerpt = ""
        if apath and (old_t is not None or new_t is not None):
            diff_excerpt = _hunk_lines(hunks_by_path.get(str(obs.get("path") or apath), []), str(obs.get("path") or apath))

        cand: dict[str, Any] = {
            "memory_id": mid,
            "memory_version": int(md["memory_version"]),
            "title": md["title"],
            "kind": md["kind"],
            "lifecycle": md["lifecycle"],
            "anchor_id": aid,
            "rel": str(rel),
            "role": str(role),
            "strength": str(strength),
            "weight": float(weight),
            "watch_scope": ad.get("watch_scope"),
            "freshness": fresh,
            "hint_level": hint,
            "overlap_lines": overlap_lines,
            "overlap_ratio": overlap_ratio,
            "match_state": mstate,
            "norm_hash_changed": norm_hash_changed,
            "sig_hash_changed": sig_hash_changed,
            "file_deleted": file_deleted,
            "symbol_missing": symbol_missing,
            "moved_candidate": moved,
            "feedback_signals": feedback_signals,
            "current_path": obs.get("path") or apath,
            "current_lines": [obs.get("start_line"), obs.get("end_line")],
            "verified_lines": [s_l, e_l],
            "verified_rev_id": ad.get("verified_rev_id"),
            "target_rev_id": target_snap["snapshot_id"],
            "before_excerpt": (ad.get("code_excerpt_at_verified") or "")[:2000],
            "diff_excerpt": diff_excerpt,
        }
        candidates.append(cand)
        hint_counts[hint] += 1

    candidates.sort(
        key=lambda c: (_HINT_ORDER.get(str(c["hint_level"]), 9), str(c["memory_id"]), str(c["anchor_id"]), str(c["rel"]))
    )

    batch_id: str | None = None
    if persist_inbox:
        batch_id = new_id("ib")
        now = now_iso()
        with store.tx() as c:
            c.execute(
                "INSERT INTO impact_batches (batch_id, repo_id, base_rev_id, target_rev_id, policy_json, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, 'open', ?)",
                (batch_id, info.repo_id, str(base), str(target_snap["snapshot_id"]), orjson.dumps(policy).decode("utf-8"), now),
            )
            for item in candidates:
                c.execute(
                    "INSERT OR REPLACE INTO impact_items "
                    "(batch_id, memory_id, anchor_id, hint_level, facts_json, status, resolution_json, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'pending', NULL, ?)",
                    (
                        batch_id,
                        item["memory_id"],
                        item["anchor_id"],
                        item["hint_level"],
                        orjson.dumps(item, option=orjson.OPT_SORT_KEYS).decode("utf-8"),
                        now,
                    ),
                )

    return {
        "base": base,
        "target": target,
        "base_snapshot_id": base_snap["snapshot_id"],
        "target_snapshot_id": target_snap["snapshot_id"],
        "repo_id": info.repo_id,
        "files": files,
        "candidates": candidates,
        "candidate_count": len(candidates),
        "hint_counts": hint_counts,
        "batch_id": batch_id,
    }


def diff_hunks_cached(
    path: str,
    old_t: str,
    new_t: str,
    cache: dict[str, list[dict[str, int]]],
) -> list[dict[str, int]]:
    if path not in cache:
        cache[path] = list(memory_shim().diff_hunks_from_texts(old_t, new_t))
    return cache[path]


def resolve_impacts(
    ops: Any,
    store: Store,
    *,
    decisions: list[dict[str, Any]],
    actor: str = "agent:repomem",
    actor_role: str = "agent",
    allow_agent_hard_delete: bool = False,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Apply upper-layer dispositions per item (each item its own atomic transaction)."""
    results: list[dict[str, Any]] = []
    counts = {"ok": 0, "conflict": 0, "not_found": 0, "denied": 0, "error": 0, "deferred": 0}
    kept_versions: dict[tuple[str, int, str], int] = {}
    for d in decisions:
        action = str(d.get("action") or "")
        mid = str(d.get("memory_id") or "")
        reason = str(d.get("reason") or f"resolve_impacts {action}")
        entry: dict[str, Any] = {"memory_id": mid, "action": action, "status": "ok"}
        try:
            if action not in IMPACT_ACTIONS:
                raise ValidationError(f"Unknown impact action: {action!r}")
            if action == "defer":
                entry["result"] = {"deferred": True, "memory_id": mid}
                entry["status"] = "deferred"
                counts["deferred"] += 1
            else:
                if action == "keep":
                    rev = str(d.get("rev") or d.get("target_rev") or "worktree")
                    base_version = d.get("base_version")
                    # Several anchors may share a single reviewed memory version.
                    # Only a successful keep in this batch can advance that version.
                    key = (mid, base_version, rev) if batch_id and d.get("anchor_id") and base_version else None
                    res = ops.keep(
                        mid,
                        base_version=kept_versions.get(key, base_version) if key else base_version,
                        rev=rev,
                        anchor_id=d.get("anchor_id"),
                        actor=actor,
                        actor_role=actor_role,
                        reason=reason,
                    )
                    if key:
                        kept_versions[key] = res["version"]
                elif action == "rebind":
                    res = ops.rebind(
                        mid,
                        base_version=d.get("base_version"),
                        rev=str(d.get("rev") or d.get("target_rev") or "worktree"),
                        anchor_id=d.get("anchor_id"),
                        updates=d.get("updates"),
                        actor=actor,
                        actor_role=actor_role,
                        reason=reason,
                    )
                elif action == "patch":
                    res = ops.patch(
                        mid,
                        base_version=d.get("base_version"),
                        changes=d.get("changes") or {},
                        actor=actor,
                        actor_role=actor_role,
                        reason=reason,
                        rebind_to_rev=d.get("rebind_to_rev"),
                    )
                elif action == "supersede":
                    res = ops.supersede(
                        mid,
                        base_version=d.get("base_version"),
                        new_memory=d.get("new_memory") or {},
                        actor=actor,
                        actor_role=actor_role,
                        reason=reason,
                    )
                elif action == "archive":
                    res = ops.archive(
                        mid,
                        base_version=d.get("base_version"),
                        actor=actor,
                        actor_role=actor_role,
                        reason=reason,
                    )
                else:  # delete inside resolve_impacts defaults to safe soft delete unless explicitly confirmed.
                    if d.get("hard_delete"):
                        res = ops.delete(
                            ids=[mid],
                            confirmation_token=str(d.get("confirmation_token") or ""),
                            actor=actor,
                            actor_role=actor_role,
                            reason=reason,
                        )
                    else:
                        res = ops.archive(
                            mid,
                            base_version=d.get("base_version"),
                            actor=actor,
                            actor_role=actor_role,
                            reason=reason,
                        )
                entry["result"] = res
                entry["status"] = "ok"
                counts["ok"] += 1
        except RepomemError as exc:
            code = exc.code
            if code == "conflict":
                entry["status"] = "conflict"
                counts["conflict"] += 1
            elif code == "not_found":
                entry["status"] = "not_found"
                counts["not_found"] += 1
            elif code in ("permission_denied", "locked_memory"):
                entry["status"] = "denied"
                counts["denied"] += 1
            else:
                entry["status"] = "error"
                counts["error"] += 1
            entry["error"] = {"code": code, "message": str(exc), "details": exc.details}
        except Exception as exc:  # defensive isolation per item
            entry["status"] = "error"
            entry["error"] = {"code": "repomem_error", "message": str(exc)}
            counts["error"] += 1

        if batch_id and mid:
            st = (
                "deferred" if entry["status"] == "deferred"
                else ("resolved" if entry["status"] == "ok" else "pending")
            )
            with store.tx() as c:
                c.execute(
                    "UPDATE impact_items SET status = ?, resolution_json = ?, updated_at = ? "
                    "WHERE batch_id = ? AND memory_id = ? AND (? IS NULL OR anchor_id = ?)",
                    (
                        st,
                        orjson.dumps({"action": action, "status": entry["status"]}).decode("utf-8"),
                        now_iso(),
                        batch_id,
                        mid,
                        d.get("anchor_id"),
                        d.get("anchor_id"),
                    ),
                )
        results.append(entry)

    return {"batch_id": batch_id, "results": results, "counts": counts}
