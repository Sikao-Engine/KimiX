"""JSONL and Markdown+frontmatter projection export/import for RepoMem."""

from __future__ import annotations

from typing import Any

import apsw
import orjson

from .constants import (
    ANCHOR_KINDS,
    ANCHOR_RELS,
    ANCHOR_ROLES,
    ANCHOR_STRENGTHS,
    LIFECYCLES,
    LINK_RELS,
    SCHEMA_VERSION,
    TRUST_LEVELS,
    WATCH_SCOPES,
)
from .errors import ValidationError
from .hashing import canonical_json
from .native_bridge import memory_shim
from .paths import normalize_repo_path
from .store import ANCHOR_COLS, Store, now_iso


def _export_record(store: Store, mid: str) -> dict[str, Any] | None:
    row = store.get_memory_raw(mid)
    if row is None:
        return None
    cur = store.conn.execute(
        "SELECT l.rel, l.role, l.strength, l.weight, "
        + ", ".join(f"a.{c}" for c in ANCHOR_COLS)
        + " FROM memory_anchors l JOIN anchors a ON a.id = l.anchor_id "
        "WHERE l.memory_id = ? ORDER BY a.id, l.rel, l.role",
        (mid,),
    )
    anchors = []
    for r in cur.fetchall():
        rel, role, strength, weight = r[:4]
        ad = dict(zip(ANCHOR_COLS, r[4:]))
        anchors.append({
            "rel": rel, "role": role, "strength": strength, "weight": weight,
            "anchor": ad,
        })
    links = store.links_for(mid)
    return {
        "schema_version": SCHEMA_VERSION,
        "type": "memory",
        "memory": row,
        "anchors": anchors,
        "links": links,
    }


def export_jsonl(
    store: Store,
    *,
    ids: list[str] | None = None,
    lifecycles: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Export canonical JSONL lines (sorted by memory id)."""
    if ids is not None:
        mid_list = sorted(set(str(x) for x in ids))
    else:
        q = "SELECT id FROM memories"
        params: list[Any] = []
        if lifecycles is not None:
            q += " WHERE lifecycle IN (" + ",".join("?" for _ in lifecycles) + ")"
            params.extend(lifecycles)
        q += " ORDER BY id"
        mid_list = [str(r[0]) for r in store.conn.execute(q, params).fetchall()]
    lines = []
    for mid in mid_list:
        rec = _export_record(store, mid)
        if rec is not None:
            lines.append(canonical_json(rec))
    return "\n".join(lines) + ("\n" if lines else "")


def export_markdown(
    store: Store,
    *,
    ids: list[str] | None = None,
    lifecycles: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Human-readable Markdown projection with JSON-compatible YAML frontmatter."""
    if ids is not None:
        mid_list = sorted(set(str(x) for x in ids))
    else:
        q = "SELECT id FROM memories"
        params: list[Any] = []
        if lifecycles is not None:
            q += " WHERE lifecycle IN (" + ",".join("?" for _ in lifecycles) + ")"
            params.extend(lifecycles)
        q += " ORDER BY id"
        mid_list = [str(r[0]) for r in store.conn.execute(q, params).fetchall()]
    docs: list[str] = []
    for mid in mid_list:
        rec = _export_record(store, mid)
        if rec is None:
            continue
        m = rec["memory"]
        fm = {
            "schema_version": SCHEMA_VERSION,
            "type": "memory",
            "id": m["id"],
            "kind": m["kind"],
            "lifecycle": m["lifecycle"],
            "trust_level": m["trust_level"],
            "version": m["version"],
            "record_json": canonical_json(rec),
        }
        body_md = f"# {m['title']}\n\n```json repomem-body\n{canonical_json(orjson.loads(m['body_json']))}\n```\n"
        # Frontmatter is pure JSON (valid YAML 1.2), making round-trip exact without PyYAML.
        docs.append("---\n" + canonical_json(fm) + "\n---\n\n" + body_md)
    return "\n---\n\n".join(docs) + ("\n" if docs else "")


def parse_jsonl_records(text: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = orjson.loads(s)
        except Exception as exc:
            raise ValidationError(f"Invalid JSONL at line {idx}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValidationError(f"JSONL line {idx} must be an object")
        out.append(obj)
    return out


def parse_markdown_records(text: str) -> list[dict[str, Any]]:
    """Parse Markdown frontmatter documents exported by export_markdown (plus plain fm docs)."""
    import regex as re

    fm_re = re.compile(r"(?:^|\n)---\r?\n(\{.*?\})\r?\n---", re.DOTALL)
    out: list[dict[str, Any]] = []
    for m in fm_re.finditer(text):
        fm_raw = m.group(1).strip()
        try:
            fm = orjson.loads(fm_raw)
        except Exception as exc:
            raise ValidationError(f"Invalid frontmatter JSON: {exc}") from exc
        if not isinstance(fm, dict):
            raise ValidationError("Frontmatter must be an object")
        if "record_json" in fm:
            rec = orjson.loads(fm["record_json"])
            if isinstance(rec, dict):
                out.append(rec)
        else:
            out.append(fm)
    if not out and text.strip():
        raise ValidationError("No valid RepoMem Markdown frontmatter blocks found")
    return out


def import_records(
    svc: Any,
    records: list[dict[str, Any]],
    *,
    dry_run: bool = False,
    allow_update: bool = False,
    default_trust_level: str = "untrusted_import",
    actor: str = "importer",
) -> dict[str, Any]:
    """Import one atomic batch, restoring references only after their endpoints exist."""
    try:
        with svc.store.tx():
            return _import_in_tx(svc, records, dry_run, allow_update, default_trust_level, actor)
    except apsw.ConstraintError as exc:
        raise ValidationError(f"Invalid imported record: {exc}") from exc


def _import_in_tx(
    svc: Any, records: list[dict[str, Any]], dry_run: bool, allow_update: bool,
    default_trust_level: str, actor: str,
) -> dict[str, Any]:
    prepared: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, rec in enumerate(records):
        try:
            if not isinstance(rec, dict):
                raise ValidationError("Record must be a JSON object")
            if int(rec.get("schema_version", SCHEMA_VERSION)) != SCHEMA_VERSION:
                raise ValidationError(f"Unsupported schema_version: {rec.get('schema_version')}")
            m = rec.get("memory") if rec.get("type") == "memory" else rec
            if not isinstance(m, dict):
                raise ValidationError("Record missing 'memory' object")
            body = m.get("body")
            if body is None:
                body = orjson.loads(m["body_json"])
            kws = m.get("keywords")
            if kws is None:
                kws = orjson.loads(m["keywords_json"]) if m.get("keywords_json") else []
            scp = m.get("scope")
            if scp is None:
                scp = orjson.loads(m["scope_json"]) if m.get("scope_json") else {}
            title = str(memory_shim().redact_secrets(str(m.get("title") or "")))
            if not title.strip():
                raise ValidationError("Imported memory title cannot be empty")
            if not isinstance(m.get("id"), str) or not m["id"].strip() or m["id"] in seen:
                raise ValidationError("Imported memory IDs must be non-empty and unique")
            seen.add(m["id"])
            trig = str(memory_shim().redact_secrets(str(m.get("trigger_text") or "")))
            from .models import normalize_body

            norm_body = normalize_body(str(m["kind"]), body)
            anchors_spec: list[dict[str, Any]] = []
            for a in rec.get("anchors") or []:
                ad = dict(a.get("anchor") or {})
                if not ad.get("id") or not ad.get("verified_rev_id"):
                    raise ValidationError("Imported anchors require an ID and a verified revision")
                ad["repo_id"] = svc.info.repo_id
                ad["path"] = normalize_repo_path(str(ad.get("path") or ""), allow_glob=ad.get("kind") == "path_glob")
                for k in ("rel", "role", "strength", "weight"):
                    if k in a:
                        ad[k] = a[k]
                if (
                    ad.get("kind") not in ANCHOR_KINDS
                    or ad.get("watch_scope") not in WATCH_SCOPES
                    or ad.get("rel", "applies_to") not in ANCHOR_RELS
                    or ad.get("role", "primary") not in ANCHOR_ROLES
                    or ad.get("strength", "explicit") not in ANCHOR_STRENGTHS
                ):
                    raise ValidationError("Invalid imported anchor kind, watch scope or relationship")
                ad["weight"] = float(ad.get("weight", 1.0))
                # Import anchors by structure without re-binding to current code blindly:
                # anchor id preserved; bound hashes preserved from export when unchanged.
                anchors_spec.append(ad)
            item = {
                "id": str(m["id"]),
                "kind": str(m["kind"]),
                "title": title,
                "trigger_text": trig,
                "body": norm_body,
                "keywords": [str(k) for k in (kws or [])],
                "scope": scp if isinstance(scp, dict) else {},
                "lifecycle": str(m.get("lifecycle") or "draft"),
                "trust_level": (
                    default_trust_level
                    if m.get("trust_level") == "human_verified" and default_trust_level == "untrusted_import"
                    else str(m.get("trust_level") or default_trust_level)
                ),
                "importance": float(m.get("importance", 0.5)),
                "branch_scope": str(m.get("branch_scope") or "*"),
                "created_by": str(m.get("created_by") or actor),
                "created_at": m.get("created_at"),
                "updated_at": m.get("updated_at"),
                "anchors_spec": anchors_spec if "anchors" in rec else None,
                "links": rec.get("links") or [],
            }
            if item["lifecycle"] not in LIFECYCLES or item["trust_level"] not in TRUST_LEVELS:
                raise ValidationError("Invalid lifecycle or trust level")
            for link in item["links"]:
                if (not isinstance(link, dict) or link.get("rel") not in LINK_RELS
                        or item["id"] not in (link.get("src_id"), link.get("dst_id"))
                        or not link.get("src_id") or not link.get("dst_id") or link["src_id"] == link["dst_id"]):
                    raise ValidationError("Invalid imported memory link")
                link["weight"] = float(link.get("weight", 1.0))
            existing = svc.store.get_memory_raw(item["id"])
            if existing is not None:
                if not allow_update:
                    conflicts.append({"id": item["id"], "existing_version": int(existing["version"]), "incoming_version": int(m.get("version", 1))})
                    continue
                if existing["kind"] != item["kind"]:
                    raise ValidationError("Import updates cannot change a memory's kind")
                svc.store.check_write_access(existing, svc.actor_role)
                item["base_version"] = existing["version"]
            prepared.append(item)
        except Exception as exc:
            errors.append({"index": idx, "error": str(exc)})

    if errors:
        raise ValidationError(f"Import validation failed ({len(errors)} errors): {errors[0]['error']}", errors=errors)

    if dry_run:
        return {
            "dry_run": True,
            "would_import": [p["id"] for p in prepared],
            "conflicts": conflicts,
            "count": len(prepared),
        }

    imported = [item["id"] for item in prepared]
    conn = svc.store.conn
    # Detach only the relations being replaced. Never overwrite a shared anchor.
    replacing = [item["id"] for item in prepared if "base_version" in item and item["anchors_spec"] is not None]
    if replacing:
        conn.executemany("DELETE FROM memory_anchors WHERE memory_id = ?", [(mid,) for mid in replacing])
        svc.store.gc_orphan_anchors(conn=conn)
    for item in prepared:
        mid = item["id"]
        fields = {k: item[k] for k in (
            "title", "trigger_text", "body", "keywords", "scope", "lifecycle", "trust_level",
            "importance", "branch_scope",
        )}
        if "base_version" in item:
            svc.patch(mid, base_version=item["base_version"], changes=fields, actor=actor, reason="Import update")
        else:
            svc._add_in_tx(
                conn, id=mid, kind=item["kind"], **fields, actor=actor,
                created_by=item["created_by"], created_at=item["created_at"], updated_at=item["updated_at"],
            )
        if item["anchors_spec"]:
            _restore_anchors_direct(svc.store, mid, item["anchors_spec"])

    for item in prepared:
        for link in item["links"]:
            # Both endpoints export the edge. Only an imported source may create it.
            if link["src_id"] != item["id"] or svc.store.get_memory_raw(link["dst_id"]) is None:
                continue
            conn.execute(
                "INSERT INTO memory_links (src_id, dst_id, rel, weight, created_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(src_id, dst_id, rel) DO UPDATE SET weight = excluded.weight",
                (link["src_id"], link["dst_id"], link["rel"], link["weight"], link.get("created_at") or now_iso()),
            )

    return {"dry_run": False, "imported": imported, "count": len(imported), "conflicts": conflicts}


def _restore_anchors_direct(store: Store, mid: str, specs: list[dict[str, Any]]) -> None:
    """Insert imported anchor rows preserving their bound hashes and relationships."""
    with store.tx() as c:
        for spec in specs:
            ad = {k: spec.get(k) for k in ANCHOR_COLS}
            cols = ", ".join(ANCHOR_COLS)
            existing = c.execute(f"SELECT {cols} FROM anchors WHERE id = ?", (ad["id"],)).fetchone()
            if existing is None:
                store.insert_anchor(ad, conn=c)
            elif dict(zip(ANCHOR_COLS, existing)) != ad:
                raise ValidationError(f"Conflicting imported anchor: {ad['id']}")
            store.link_anchor_row(
                mid,
                str(ad["id"]),
                str(spec.get("rel") or "applies_to"),
                str(spec.get("role") or "primary"),
                str(spec.get("strength") or "explicit"),
                float(spec.get("weight", 1.0)),
                conn=c,
            )
        store.sync_fts(mid, conn=c)
