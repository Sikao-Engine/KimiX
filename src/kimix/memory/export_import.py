"""JSONL and Markdown+frontmatter projection export/import for RepoMem."""

from __future__ import annotations

from typing import Any

import orjson

from .constants import SCHEMA_VERSION
from .errors import ValidationError
from .hashing import canonical_json
from .native_bridge import memory_shim
from .store import ANCHOR_COLS, Store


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
    out: list[dict[str, Any]] = []
    chunks = text.split("\n---\n")
    for chunk in chunks:
        c = chunk.strip()
        if not c:
            continue
        if c.startswith("---\n"):
            c = c[4:]
        if not c.startswith("{"):
            raise ValidationError("Markdown document missing JSON frontmatter")
        end = c.find("\n---")
        if end == -1:
            raise ValidationError("Unclosed Markdown frontmatter block")
        fm_raw = c[:end].strip()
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
    """Validate + redact + import records through RepomemService backend methods."""
    prepared: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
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
            if not title:
                raise ValidationError("Imported memory title cannot be empty")
            trig = str(memory_shim().redact_secrets(str(m.get("trigger_text") or "")))
            from .models import normalize_body

            norm_body = normalize_body(str(m["kind"]), body)
            anchors_spec: list[dict[str, Any]] = []
            for a in rec.get("anchors") or []:
                ad = dict(a.get("anchor") or {})
                for k in ("rel", "role", "strength", "weight"):
                    if k in a:
                        ad[k] = a[k]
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
                "anchors_spec": anchors_spec,
                "links": rec.get("links") or [],
            }
            existing = svc.store.get_memory_raw(item["id"]) if getattr(svc, "store", None) is not None else None
            if existing is not None:
                if not allow_update:
                    conflicts.append({"id": item["id"], "existing_version": int(existing["version"]), "incoming_version": int(m.get("version", 1))})
                    continue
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

    imported: list[str] = []
    for item in prepared:
        anchors_spec = item.pop("anchors_spec")
        links = item.pop("links")
        created_at = item.pop("created_at", None)
        updated_at = item.pop("updated_at", None)
        res = svc.add(
            id=item["id"],
            kind=item["kind"],
            title=item["title"],
            trigger_text=item["trigger_text"],
            body=item["body"],
            keywords=item["keywords"],
            scope=item["scope"],
            lifecycle=item["lifecycle"],
            trust_level=item["trust_level"],
            importance=item["importance"],
            branch_scope=item["branch_scope"],
            created_by=item["created_by"],
            actor=actor,
            dedupe="off",
            allow_existing_id_update=allow_update,
        )
        mid = item["id"]
        # Restore explicit timestamps if provided (round-trip fidelity).
        if created_at or updated_at:
            svc.store.conn.execute(
                "UPDATE memories SET created_at = COALESCE(?, created_at), updated_at = COALESCE(?, updated_at) WHERE id = ?",
                (created_at, updated_at, mid),
            )
        imported.append(mid)
        _ = (res, links)
        # Re-bind imported anchor relations preserving exported anchor rows directly.
        if svc.store is not None and anchors_spec:
            _restore_anchors_direct(svc.store, mid, anchors_spec)

    return {"dry_run": False, "imported": imported, "count": len(imported), "conflicts": conflicts}


def _restore_anchors_direct(store: Store, mid: str, specs: list[dict[str, Any]]) -> None:
    """Insert imported anchor rows preserving their bound hashes and relationships."""
    with store.tx() as c:
        for spec in specs:
            ad = {k: spec.get(k) for k in ANCHOR_COLS}
            if not ad["id"]:
                continue
            cols = ", ".join(ANCHOR_COLS)
            ph = ", ".join("?" for _ in ANCHOR_COLS)
            vals = [ad.get(k) for k in ANCHOR_COLS]
            c.execute(f"INSERT OR IGNORE INTO anchors ({cols}) VALUES ({ph})", vals)
            store.link_anchor_row(
                mid,
                str(ad["id"]),
                str(spec.get("rel") or "applies_to"),
                str(spec.get("role") or "primary"),
                str(spec.get("strength") or "explicit"),
                float(spec.get("weight") or 1.0),
                conn=c,
            )
        store.gc_orphan_anchors(conn=c)
        store.sync_fts(mid, conn=c)
