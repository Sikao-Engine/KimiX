"""Line-drift anchor projection and freshness computation.

Writes ONLY to anchor_observations (derived cache). Never advances anchors.bound_*
or anchors.verified_rev_id except through explicit keep/verify/rebind actions.
"""

from __future__ import annotations

import uuid
from typing import Any

from .constants import MAX_EXCERPT_CHARS
from .errors import ValidationError
from .git_env import (
    changed_files_between,
    file_text_at_snapshot,
    file_text_from_bytes,
    read_worktree_file_bytes,
    run_git,
    snapshot_for_rev,
)
from .models import GitRepoInfo
from .native_bridge import memory_compat, memory_shim
from .paths import normalize_repo_path
from .store import Store, now_iso
from .structure import StructureAdapter

MATCH_STATES = (
    "unchanged",
    "shifted",
    "moved_candidate",
    "partial",
    "modified",
    "deleted",
    "ambiguous",
)


def new_anchor_id() -> str:
    return f"anc_{uuid.uuid4().hex}"


def make_anchor_row(
    spec: dict[str, Any],
    *,
    repo_id: str,
    info: GitRepoInfo,
    store: Store,
    rev: str = "worktree",
    anchor_id: str | None = None,
    adapter: StructureAdapter | None = None,
) -> dict[str, Any]:
    """Build a fully hashed anchor row (not yet inserted) from user spec."""
    mc = memory_compat()
    kind = str(spec.get("kind") or "range")
    if kind not in mc.ANCHOR_KINDS:
        raise ValidationError(f"Invalid anchor kind: {kind!r}")
    raw_path = spec.get("path")
    path: str | None = None
    if raw_path is not None and str(raw_path) != "":
        path = normalize_repo_path(str(raw_path), allow_glob=(kind == "path_glob"))
    if kind != "path_glob" and not path:
        raise ValidationError(f"Anchor kind {kind} requires a non-empty path")

    watch_scope = str(
        spec.get("watch_scope")
        or ("path_glob" if kind == "path_glob" else ("file" if kind == "file" else "range"))
    )
    if watch_scope not in mc.WATCH_SCOPES:
        raise ValidationError(f"Invalid watch_scope: {watch_scope!r}")

    start_line = spec.get("start_line")
    end_line = spec.get("end_line")
    target_rev = str(spec.get("rev") or rev or "worktree")
    snap = snapshot_for_rev(info, target_rev, store)
    norm = path or ""
    full_text: str | None = None
    if norm and kind != "path_glob":
        full_text = file_text_at_snapshot(info, snap, norm, store)
        if full_text is None:
            data = read_worktree_file_bytes(info.root, norm)
            if data is not None:
                full_text = file_text_from_bytes(data)

    s_l: int | None = int(start_line) if start_line is not None else None
    e_l: int | None = int(end_line) if end_line is not None else None
    bound_sig: str | None = None
    warning_sig: str | None = None

    if kind in ("range", "symbol") or (s_l is not None and e_l is not None and kind != "file"):
        if full_text is None and kind != "symbol":
            raise ValidationError(f"Cannot anchor range on missing file: {norm}")
        if s_l is None or e_l is None:
            raise ValidationError("range anchor requires integer start_line and end_line")
        if s_l < 1 or e_l < s_l:
            raise ValidationError(f"Invalid anchor line span [{s_l}, {e_l}]")
        if full_text is not None:
            n_lines = len(mc.split_lines(full_text))
            if s_l > n_lines:
                raise ValidationError(f"start_line {s_l} exceeds file line count {n_lines} for {norm}")
            e_l = min(e_l, n_lines)
        bound_blob = mc.blob_hash(full_text.encode("utf-8")) if full_text is not None else None
        bound_range = (
            str(memory_shim().range_hash(full_text, s_l, e_l))
            if full_text is not None and s_l and e_l
            else None
        )
        bound_norm = (
            str(memory_shim().norm_hash(full_text, s_l, e_l))
            if full_text is not None and s_l and e_l
            else None
        )
        excerpt = ""
        if full_text is not None and s_l and e_l:
            lines = mc.split_lines(full_text)
            excerpt = "\n".join(lines[s_l - 1 : min(e_l, len(lines))])[:MAX_EXCERPT_CHARS]
    else:
        bound_blob = mc.blob_hash(full_text.encode("utf-8")) if full_text is not None else None
        bound_range = None
        if full_text is not None:
            n_lines = max(1, len(mc.split_lines(full_text)))
            bound_norm = str(memory_shim().norm_hash(full_text, 1, n_lines))
        else:
            bound_norm = None
        excerpt = (full_text or "")[:MAX_EXCERPT_CHARS]

    if watch_scope == "signature":
        if adapter is None or getattr(adapter, "name", "null") == "null":
            warning_sig = "signature_scope_requires_adapter"

    aid = anchor_id or str(spec.get("id") or new_anchor_id())
    row = {
        "id": aid,
        "repo_id": repo_id,
        "kind": kind,
        "path": path,
        "start_line": s_l,
        "end_line": e_l,
        "byte_start": spec.get("byte_start"),
        "byte_end": spec.get("byte_end"),
        "symbol_key": spec.get("symbol_key"),
        "watch_scope": watch_scope,
        "verified_rev_id": snap["snapshot_id"],
        "bound_blob_hash": bound_blob,
        "bound_range_hash": bound_range,
        "bound_norm_hash": bound_norm,
        "bound_sig_hash": bound_sig,
        "code_excerpt_at_verified": excerpt,
        "version": 1,
    }
    if warning_sig:
        row["_warning"] = warning_sig
    return row


def _base_snapshot_for_anchor(anchor: dict[str, Any], info: GitRepoInfo, store: Store) -> dict[str, Any]:
    vid = str(anchor["verified_rev_id"])
    row = store.get_snapshot_row(vid)
    if row is not None:
        return row
    if vid.startswith("commit:"):
        sha = vid.removeprefix("commit:")
        return {
            "snapshot_id": vid,
            "kind": "commit",
            "commit_sha": sha,
            "base_commit_sha": sha,
            "branch": info.branch,
            "worktree_id": info.worktree_id,
            "tree_hash": "",
        }
    return {
        "snapshot_id": vid,
        "kind": "worktree",
        "commit_sha": None,
        "base_commit_sha": info.head_sha,
        "branch": info.branch,
        "worktree_id": info.worktree_id,
        "tree_hash": vid.removeprefix("ws:"),
    }


def _find_rename_path(
    info: GitRepoInfo, base_vid: str, target_vid: str, old_path: str
) -> str | None:
    base_spec = base_vid.removeprefix("commit:") if base_vid.startswith("commit:") else None
    target_spec = target_vid.removeprefix("commit:") if target_vid.startswith("commit:") else None
    if base_spec is None or target_spec is None:
        return None
    rc, out, _ = run_git(["diff", "-M", "--name-status", "-z", base_spec, target_spec], info.root)
    if rc != 0:
        return None
    tokens = [t for t in out.split(b"\x00") if t]
    i = 0
    while i < len(tokens):
        st = tokens[i].decode("ascii", errors="replace")
        if st.startswith("R") and i + 2 < len(tokens):
            old_p = tokens[i + 1].decode("utf-8", errors="replace")
            new_p = tokens[i + 2].decode("utf-8", errors="replace")
            if old_p == old_path:
                return new_p
            i += 3
        else:
            i += 2
    return None


def _find_moved_block(
    info: GitRepoInfo,
    store: Store,
    base_vid: str,
    target_vid: str,
    anchor: dict[str, Any],
    target_snap: dict[str, Any],
) -> tuple[str, int, int, float] | None:
    mc = memory_compat()
    bound_nh = anchor.get("bound_norm_hash")
    s_l = anchor.get("start_line")
    e_l = anchor.get("end_line")
    if not bound_nh or not s_l or not e_l:
        return None
    span_len = max(1, int(e_l) - int(s_l) + 1)
    base_spec = base_vid.removeprefix("commit:") if base_vid.startswith("commit:") else base_vid
    target_spec = "worktree" if target_snap["kind"] == "worktree" else target_vid.removeprefix("commit:")
    changes = changed_files_between(info, base_spec, target_spec)
    cand_paths = sorted({str(c["path"]) for c in changes if c["status"] != "D" and c["path"] != anchor["path"]})
    budget = 0
    best_dice: tuple[str, int, int, float] | None = None
    for cp in cand_paths[:40]:
        text = file_text_at_snapshot(info, target_snap, cp, store)
        if text is None:
            continue
        lines = mc.split_lines(text)
        max_s = min(len(lines) - span_len + 1, 1200)
        for s in range(1, max(1, max_s + 1)):
            e = s + span_len - 1
            if e > len(lines):
                break
            budget += 1
            if budget > 30000:
                break
            if str(memory_shim().norm_hash(text, s, e)) == bound_nh:
                return (cp, s, e, 1.0)
            if span_len <= 40:
                block_norm = "\n".join(lines[s - 1 : e]).strip()
                excerpt_norm = (anchor.get("code_excerpt_at_verified") or "").strip()
                if excerpt_norm and block_norm:
                    dice = float(mc.dice_bigrams(block_norm, excerpt_norm))
                    if dice >= 0.85 and (best_dice is None or dice > best_dice[3]):
                        best_dice = (cp, s, e, round(dice, 4))
    return best_dice


def _obs_defaults(obs: dict[str, Any], aid: str, sid: str) -> dict[str, Any]:
    out = {
        "path": None,
        "start_line": None,
        "end_line": None,
        "match_state": "deleted",
        "norm_hash": None,
        "sig_hash": None,
        "candidate_path": None,
        "candidate_start_line": None,
        "candidate_end_line": None,
        "confidence": 1.0,
        "observed_at": now_iso(),
    }
    out.update(obs)
    out["anchor_id"] = aid
    out["snapshot_id"] = sid
    return out


def _compute_observation(
    anchor: dict[str, Any],
    target_snap: dict[str, Any],
    info: GitRepoInfo,
    store: Store,
    adapter: StructureAdapter | None,
) -> dict[str, Any]:
    mc = memory_compat()
    path = anchor.get("path")
    kind = str(anchor["kind"])
    aid = str(anchor["id"])
    sid = str(target_snap["snapshot_id"])
    if kind == "path_glob" or not path:
        return _obs_defaults({"path": path, "match_state": "unchanged" if path else "deleted"}, aid, sid)

    target_text = file_text_at_snapshot(info, target_snap, path, store)
    base_snap = _base_snapshot_for_anchor(anchor, info, store)
    old_text = file_text_at_snapshot(info, base_snap, path, store)

    effective_path = path
    if target_text is None:
        renamed = _find_rename_path(info, str(anchor["verified_rev_id"]), sid, path)
        if renamed is not None:
            effective_path = renamed
            target_text = file_text_at_snapshot(info, target_snap, renamed, store)

    if target_text is None:
        moved = _find_moved_block(info, store, str(anchor["verified_rev_id"]), sid, anchor, target_snap)
        if moved is not None:
            cp, cs, ce, conf = moved
            return _obs_defaults(
                {
                    "path": path,
                    "match_state": "moved_candidate",
                    "candidate_path": cp,
                    "candidate_start_line": cs,
                    "candidate_end_line": ce,
                    "confidence": conf,
                },
                aid,
                sid,
            )
        return _obs_defaults(
            {"path": path, "start_line": anchor.get("start_line"), "end_line": anchor.get("end_line"), "match_state": "deleted"},
            aid,
            sid,
        )

    path_changed = effective_path != path
    if kind == "file" or anchor.get("watch_scope") == "file":
        if anchor.get("bound_blob_hash") and mc.blob_hash(target_text.encode("utf-8")) == anchor["bound_blob_hash"] and not path_changed:
            return _obs_defaults(
                {
                    "path": effective_path,
                    "start_line": anchor.get("start_line"),
                    "end_line": anchor.get("end_line"),
                    "match_state": "unchanged",
                    "norm_hash": anchor.get("bound_norm_hash"),
                },
                aid,
                sid,
            )
        n_lines = max(1, len(mc.split_lines(target_text)))
        obs_nh = str(memory_shim().norm_hash(target_text, 1, n_lines))
        state = "unchanged" if (obs_nh == anchor.get("bound_norm_hash") and not path_changed) else "modified"
        return _obs_defaults(
            {
                "path": effective_path,
                "start_line": anchor.get("start_line"),
                "end_line": anchor.get("end_line"),
                "match_state": state,
                "norm_hash": obs_nh,
            },
            aid,
            sid,
        )

    s_l = int(anchor.get("start_line") or 1)
    e_l = int(anchor.get("end_line") or s_l)
    symbol_missing = False
    if anchor.get("symbol_key") and adapter is not None:
        if adapter.resolve_symbol(str(anchor["symbol_key"]), sid) is None:
            symbol_missing = True

    if old_text is None:
        n_lines = len(mc.split_lines(target_text))
        span_len = max(1, e_l - s_l + 1)
        found: list[int] = []
        for s in range(1, max(1, n_lines - span_len + 2)):
            if s + span_len - 1 > n_lines:
                break
            if str(memory_shim().norm_hash(target_text, s, s + span_len - 1)) == anchor.get("bound_norm_hash"):
                found.append(s)
                if len(found) > 1:
                    break
        if len(found) == 1:
            s0 = found[0]
            return _obs_defaults(
                {
                    "path": effective_path,
                    "start_line": s0,
                    "end_line": s0 + span_len - 1,
                    "match_state": "unchanged" if s0 == s_l and not path_changed else "shifted",
                    "norm_hash": anchor.get("bound_norm_hash"),
                    "confidence": 0.8,
                },
                aid,
                sid,
            )
        state = "ambiguous" if len(found) > 1 else "modified"
        return _obs_defaults(
            {
                "path": effective_path,
                "start_line": found[0] if found else s_l,
                "end_line": (found[0] + span_len - 1) if found else min(e_l, n_lines),
                "match_state": state,
                "confidence": 0.5,
            },
            aid,
            sid,
        )

    mapped = memory_shim().map_span_lines(
        old_text,
        target_text,
        s_l,
        e_l,
        anchor.get("bound_norm_hash"),
        anchor.get("bound_sig_hash"),
        str(anchor.get("watch_scope") or "range"),
    )
    mstate = str(mapped["match_state"])
    if symbol_missing:
        mstate = "deleted"
    elif path_changed and mstate == "unchanged":
        mstate = "shifted"
    return _obs_defaults(
        {
            "path": effective_path,
            "start_line": mapped.get("start_line"),
            "end_line": mapped.get("end_line"),
            "match_state": mstate,
            "norm_hash": mapped.get("norm_hash"),
            "sig_hash": mapped.get("norm_hash") if anchor.get("bound_sig_hash") else None,
        },
        aid,
        sid,
    )


def project_anchor(
    anchor: dict[str, Any],
    target_snap: dict[str, Any],
    *,
    info: GitRepoInfo,
    store: Store,
    adapter: StructureAdapter | None = None,
    use_cache: bool = True,
    persist: bool = True,
    conn: Any = None,
) -> dict[str, Any]:
    """Project anchor onto target_snap. Writes observation cache only (never anchors)."""
    aid = str(anchor["id"])
    sid = str(target_snap["snapshot_id"])
    if use_cache:
        cached = store.get_observation(aid, sid, conn=conn)
        if cached is not None:
            return cached

    def _write_obs(c: Any, obs: dict[str, Any]) -> dict[str, Any]:
        store._upsert_snapshot_in_tx(c, target_snap, info.repo_id)
        if persist:
            store.put_observation(obs, conn=c)
        return obs

    if conn is not None:
        obs = _compute_observation(anchor, target_snap, info, store, adapter)
        return _write_obs(conn, obs)
    if not persist:
        return _compute_observation(anchor, target_snap, info, store, adapter)
    with store.tx() as c:
        obs = _compute_observation(anchor, target_snap, info, store, adapter)
        return _write_obs(c, obs)


def watched_freshness_for_anchor(anchor: dict[str, Any], obs: dict[str, Any]) -> str:
    state = str(obs.get("match_state"))
    if state in ("deleted", "moved_candidate", "ambiguous"):
        return "broken"
    if state in ("modified", "partial"):
        return "drifted"
    bound = anchor.get("bound_norm_hash")
    if bound is not None and obs.get("norm_hash") is not None and obs.get("norm_hash") != bound:
        return "drifted"
    return "fresh"


def memory_has_negative_signal(conn: Any, memory_id: str, since: str | None) -> bool:
    row = conn.execute(
        "SELECT 1 FROM memory_feedback WHERE memory_id = ? AND signal IN ('misleading', 'test_failed') "
        "AND (? IS NULL OR created_at >= ?) LIMIT 1",
        (memory_id, since, since),
    ).fetchone()
    if row is not None:
        return True
    row2 = conn.execute(
        "SELECT 1 FROM memory_links WHERE (src_id = ? OR dst_id = ?) AND rel = 'contradicts' LIMIT 1",
        (memory_id, memory_id),
    ).fetchone()
    return row2 is not None


def compute_memory_freshness(
    mem_row: dict[str, Any],
    anchors: list[dict[str, Any]],
    target_snap: dict[str, Any],
    *,
    info: GitRepoInfo,
    store: Store,
    adapter: StructureAdapter | None = None,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Compute orthogonal freshness for a memory and return (freshness, anchor_obs_map)."""
    kind = str(mem_row["kind"])
    rels_watch = ("applies_to", "tested_by", "demonstrated_by")
    if kind == "task_summary":
        watched = [a for a in anchors if a.get("rel") in rels_watch or a.get("rel") == "evidence_at"]
    else:
        watched = [a for a in anchors if a.get("rel") in rels_watch]
    if not watched:
        return "unknown", {}

    obs_map: dict[str, dict[str, Any]] = {}
    for a in watched:
        try:
            obs_map[str(a["id"])] = project_anchor(
                a, target_snap, info=info, store=store, adapter=adapter, conn=store.conn
            )
        except Exception:
            obs_map[str(a["id"])] = {
                "match_state": "deleted",
                "path": a.get("path"),
                "start_line": a.get("start_line"),
                "end_line": a.get("end_line"),
            }

    if kind != "task_summary" and memory_has_negative_signal(
        store.conn, str(mem_row["id"]), mem_row.get("last_verified_at") or mem_row.get("created_at")
    ):
        return "broken", obs_map

    states = [watched_freshness_for_anchor(a, obs_map[str(a["id"])]) for a in watched]
    if "broken" in states:
        return "broken", obs_map
    if "drifted" in states:
        return "drifted", obs_map
    return "fresh", obs_map


def resolve_target_snapshot(info: GitRepoInfo, store: Store, rev: str = "worktree") -> dict[str, Any]:
    return snapshot_for_rev(info, rev, store)
