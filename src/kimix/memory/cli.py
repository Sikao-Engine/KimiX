"""Human CLI for RepoMem: python -m kimix.memory.cli ..."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import orjson
import regex as re

from .constants import ANCHOR_RELS
from .errors import NotAGitRepoError, RepomemError
from .hooks import HOOK_NAMES, run_hooks_event_cli
from .service import open_repomem

_LOC_RE = re.compile(r"^(?P<path>.+):(?P<s>\d+)-(?P<e>\d+)$")


def _parse_loc(spec: str) -> tuple[str, int, int]:
    m = _LOC_RE.match(spec.strip())
    if not m:
        raise ValueError(f"Location must look like path/file.py:10-20, got {spec!r}")
    return m.group("path"), int(m.group("s")), int(m.group("e"))


def _parse_anchor_loc(spec: str) -> dict[str, Any]:
    base, _, rel = spec.rpartition(":")
    if rel not in ANCHOR_RELS:
        base, rel = spec, "applies_to"
    p, s, e = _parse_loc(base)
    return {"path": p, "start_line": s, "end_line": e, "rel": rel}


def _emit(data: Any, as_json: bool) -> None:
    if as_json:
        print(orjson.dumps(data, option=orjson.OPT_INDENT_2).decode("utf-8"))
        return
    if isinstance(data, str):
        print(data)
        return
    print(orjson.dumps(data, option=orjson.OPT_INDENT_2).decode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mem", description="RepoMem Git-native memory CLI")
    p.add_argument("--work-dir", default=".", help="Repository working directory")
    p.add_argument("--db", default=None, help="Override SQLite DB path")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("--native", choices=("auto", "1", "0"), default="auto", help="Native C++ backend mode")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")

    sp = sub.add_parser("search")
    sp.add_argument("query", nargs="?", default="")
    sp.add_argument("--path", default=None)
    sp.add_argument("--kind", action="append", dest="kinds")
    sp.add_argument("--top-k", type=int, default=10)
    sp.add_argument("--budget", type=int, default=2000)
    sp.add_argument("--mode", default="experience")
    sp.add_argument("--freshness", action="append")

    ap = sub.add_parser("at")
    ap.add_argument("location", help="path/to/file:START-END")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--context-lines", type=int, default=20)
    ap.add_argument("--include-indirect", action="store_true")

    gp = sub.add_parser("show")
    gp.add_argument("id")
    gp.add_argument("--code", choices=("verified", "live"), default="verified")
    gp.add_argument("--rev", default="worktree")

    gr = sub.add_parser("graph")
    gr.add_argument("id")
    gr.add_argument("--depth", type=int, default=2)

    adp = sub.add_parser("add")
    adp.add_argument("--kind", default="lesson")
    adp.add_argument("--title", default="")
    adp.add_argument("--body", default="{}")
    adp.add_argument("--from-file", default=None)
    adp.add_argument("--trigger", default="")
    adp.add_argument("--lifecycle", default="draft")
    adp.add_argument("--trust", default="agent_inferred")
    adp.add_argument("--anchor", action="append", default=[], help="path:s-e[:rel]")

    ed = sub.add_parser("edit")
    ed.add_argument("id")
    ed.add_argument("--version", type=int, required=True)
    ed.add_argument("--set", action="append", default=[], help="field=json_value")
    ed.add_argument("--body-patch", default=None, help="JSON object merged into body")
    ed.add_argument("--reason", default="CLI edit")

    lk = sub.add_parser("link")
    lk.add_argument("src_id")
    lk.add_argument("--dst", default=None)
    lk.add_argument("--anchor", default=None)
    lk.add_argument("--rel", default=None)
    lk.add_argument("--version", type=int, default=None)

    ulk = sub.add_parser("unlink")
    ulk.add_argument("src_id")
    ulk.add_argument("--dst", default=None)
    ulk.add_argument("--anchor-id", default=None)
    ulk.add_argument("--rel", default=None)
    ulk.add_argument("--version", type=int, default=None)

    rb = sub.add_parser("rebind")
    rb.add_argument("id")
    rb.add_argument("--version", type=int, default=None)
    rb.add_argument("--rev", default="worktree")
    rb.add_argument("--path", default=None)
    rb.add_argument("--start", type=int, default=None)
    rb.add_argument("--end", type=int, default=None)

    vf = sub.add_parser("verify")
    vf.add_argument("id")
    vf.add_argument("--version", type=int, default=None)
    vf.add_argument("--rev", default="worktree")

    rm = sub.add_parser("rm")
    rm.add_argument("ids", nargs="+")
    rm.add_argument("--hard", action="store_true")
    rm.add_argument("--yes", action="store_true")
    rm.add_argument("--purge-history", action="store_true")
    rm.add_argument("--dry-run", action="store_true")

    rs = sub.add_parser("restore")
    rs.add_argument("id")
    rs.add_argument("--version", type=int, default=None)

    lg = sub.add_parser("log")
    lg.add_argument("id")

    df = sub.add_parser("diff")
    df.add_argument("id")
    df.add_argument("--from", type=int, dest="from_v", required=True)
    df.add_argument("--to", type=int, dest="to_v", required=True)

    im = sub.add_parser("impact")
    im.add_argument("range_spec", help="BASE..TARGET or BASE")
    im.add_argument("target", nargs="?", default=None)
    im.add_argument("--persist-inbox", action="store_true")

    rv = sub.add_parser("review")
    rv.add_argument("--auto-keep-h0", action="store_true")
    rv.add_argument("--min-hint", default="H0_RELOCATED")

    ex = sub.add_parser("export")
    ex.add_argument("--format", choices=("jsonl", "md"), default="jsonl")
    ex.add_argument("--out", default=None)

    ip = sub.add_parser("import")
    ip.add_argument("path")
    ip.add_argument("--dry-run", action="store_true")
    ip.add_argument("--update", action="store_true")

    sub.add_parser("rebuild-fts")

    hk = sub.add_parser("hooks")
    hk.add_argument("action", choices=("install", "uninstall", "status"))

    gc = sub.add_parser("gc-obs")
    gc.add_argument("--max-snapshots", type=int, default=32)

    he = sub.add_parser("hooks-event", help=argparse.SUPPRESS)
    he.add_argument("args", nargs=argparse.REMAINDER)
    return p


def _run(args: argparse.Namespace) -> int:
    if args.cmd == "hooks-event":
        return run_hooks_event_cli(list(args.args))

    native_flag: bool | None = None if args.native == "auto" else (args.native == "1")
    with open_repomem(args.work_dir, db_path=args.db, native=native_flag, actor="human:cli", actor_role="human") as svc:
        c = args.cmd
        if c == "status":
            _emit(svc.status(), args.json)
        elif c == "search":
            out = svc.search(
                args.query, path=args.path, kinds=args.kinds, top_k=args.top_k,
                token_budget=args.budget, mode=args.mode, freshness=args.freshness,
            )
            if args.json:
                _emit(out, True)
            else:
                for card in out["cards"]:
                    print(f"{card['id']}  [{card['kind']}/{card['freshness']}]  {card['title']}")
                    if card["rule_preview"]:
                        print(f"    {card['rule_preview']}")
                if not out["cards"]:
                    print("No matching memories.")
        elif c == "at":
            p, s, e = _parse_loc(args.location)
            _emit(svc.reverse_lookup(p, s, e, top_k=args.top_k, context_lines=args.context_lines, include_indirect=args.include_indirect), args.json)
        elif c == "show":
            _emit(svc.get(args.id, code=args.code, rev=args.rev), args.json)
        elif c == "graph":
            _emit(svc.related(args.id, depth=args.depth), args.json)
        elif c == "add":
            if args.from_file:
                data = orjson.loads(Path(args.from_file).read_bytes())
            else:
                body = orjson.loads(args.body)
                data = {
                    "kind": args.kind, "title": args.title, "body": body,
                    "trigger_text": args.trigger, "lifecycle": args.lifecycle, "trust_level": args.trust,
                    "anchors": [_parse_anchor_loc(a) for a in args.anchor],
                }
            _emit(svc.add(**data), args.json)
        elif c == "edit":
            changes: dict[str, Any] = {}
            for kv in args.set:
                if "=" not in kv:
                    raise ValueError(f"--set expects field=json, got {kv!r}")
                k, v = kv.split("=", 1)
                changes[k.strip()] = orjson.loads(v)
            if args.body_patch:
                changes["body"] = orjson.loads(args.body_patch)
            _emit(svc.patch(args.id, base_version=args.version, changes=changes, reason=args.reason), args.json)
        elif c == "link":
            anchor_spec = _parse_anchor_loc(args.anchor) if args.anchor else None
            if anchor_spec is not None:
                rel = args.rel or str(anchor_spec.pop("rel", "applies_to"))
                anchor_spec.pop("rel", None)
                out = svc.link(args.src_id, anchor=anchor_spec, rel=rel, base_version=args.version)
            else:
                out = svc.link(args.src_id, dst_id=args.dst, rel=args.rel or "related", base_version=args.version)
            _emit(out, args.json)
        elif c == "unlink":
            _emit(svc.unlink(args.src_id, dst_id=args.dst, anchor_id=args.anchor_id, rel=args.rel, base_version=args.version), args.json)
        elif c == "rebind":
            updates = None
            if args.path or args.start or args.end:
                updates = {"path": args.path, "start_line": args.start, "end_line": args.end}
                updates = {k: v for k, v in updates.items() if v is not None}
            _emit(svc.rebind(args.id, base_version=args.version, rev=args.rev, updates=updates), args.json)
        elif c == "verify":
            _emit(svc.verify(args.id, base_version=args.version, rev=args.rev), args.json)
        elif c == "rm":
            if args.hard:
                prev = svc.delete_preview(ids=args.ids)
                if args.dry_run or not args.yes:
                    _emit({"dry_run": True, "preview": prev, "note": "pass --hard --yes to confirm hard delete"}, args.json)
                    return 0
                _emit(svc.delete(prev["ids"], prev["confirmation_token"], purge_history=args.purge_history), args.json)
            else:
                if args.dry_run:
                    _emit({"dry_run": True, "would_archive": args.ids}, args.json)
                else:
                    res = [svc.archive(mid)["changed"] for mid in args.ids]
                    _emit({"archived": args.ids, "changed": res}, args.json)
        elif c == "restore":
            _emit(svc.restore(args.id, base_version=args.version), args.json)
        elif c == "log":
            _emit(svc.history(args.id), args.json)
        elif c == "diff":
            _emit(svc.diff(args.id, args.from_v, args.to_v), args.json)
        elif c == "impact":
            if ".." in args.range_spec:
                b, t = args.range_spec.split("..", 1)
            else:
                b = args.range_spec
                t = args.target or "worktree"
            _emit(svc.evaluate_change(b, t, persist_inbox=args.persist_inbox), args.json)
        elif c == "review":
            base = svc.info.head_sha or "HEAD"
            rep = svc.evaluate_change(base, "worktree", persist_inbox=True)
            decisions = []
            if args.auto_keep_h0:
                seen = set()
                for cand in rep["candidates"]:
                    mid = cand["memory_id"]
                    key = (mid, cand["anchor_id"])
                    if cand["hint_level"] != "H0_RELOCATED" or key in seen:
                        continue
                    seen.add(key)
                    decisions.append({
                        "action": "keep", "memory_id": mid, "anchor_id": cand["anchor_id"],
                        "base_version": cand["memory_version"], "rev": rep["target_snapshot_id"],
                        "reason": "Batch keep H0_RELOCATED",
                    })
            if decisions:
                _emit(svc.resolve_impacts(decisions, batch_id=rep["batch_id"]), args.json)
            else:
                _emit({"batch_id": rep["batch_id"], "hint_counts": rep["hint_counts"], "candidates": rep["candidates"]}, args.json)
        elif c == "export":
            text = svc.export_markdown() if args.format == "md" else svc.export_jsonl()
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8", newline="\n")
                _emit({"exported_to": args.out}, args.json)
            else:
                sys.stdout.write(text)
        elif c == "import":
            fpath = Path(args.path)
            text = fpath.read_text(encoding="utf-8")
            if fpath.suffix.lower() == ".jsonl" or fpath.suffix.lower() == ".json":
                out = svc.import_jsonl(text, dry_run=args.dry_run, allow_update=args.update)
            else:
                out = svc.import_markdown(text, dry_run=args.dry_run, allow_update=args.update)
            _emit(out, args.json)
        elif c == "rebuild-fts":
            _emit(svc.rebuild_fts(), args.json)
        elif c == "hooks":
            if args.action == "install":
                _emit({"installed": svc.install_hooks()}, args.json)
            elif args.action == "uninstall":
                _emit({"uninstalled": svc.uninstall_hooks()}, args.json)
            else:
                _emit(svc.hooks_status(), args.json)
        elif c == "gc-obs":
            _emit(svc.gc_obs(args.max_snapshots), args.json)
        else:
            raise ValueError(f"Unsupported command: {c}")
    _ = HOOK_NAMES
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except NotAGitRepoError as exc:
        print(f"RepoMem disabled: {exc}", file=sys.stderr)
        return 2
    except RepomemError as exc:
        print(f"RepoMem error [{exc.code}]: {exc}", file=sys.stderr)
        if args.json:
            print(orjson.dumps({"error": exc.code, "message": str(exc), "details": exc.details}).decode("utf-8"))
        return 1
    except (ValueError, OSError) as exc:
        print(f"CLI error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
