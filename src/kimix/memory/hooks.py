"""Deterministic, LLM-free git hooks installer/uninstaller and hook event handler."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Any

from .git_env import run_git
from .models import GitRepoInfo
from .store import Store, now_iso

HOOK_NAMES = ("post-commit", "post-merge", "post-rewrite", "post-checkout")
BEGIN_MARK = "# >>> kimix-repomem >>>"
END_MARK = "# <<< kimix-repomem <<<"


def hooks_dir(info: GitRepoInfo) -> Path:
    rc, out, _ = run_git(["config", "--get", "core.hooksPath"], info.root)
    if rc == 0 and out.strip():
        raw = out.decode("utf-8", errors="replace").strip()
        p = Path(raw)
        if not p.is_absolute():
            p = info.root / p
        return p.resolve()
    return info.git_common_dir / "hooks"


def _hook_block() -> str:
    # Uses /bin/sh-safe exec via the installing Python interpreter (fallback to
    # python on PATH if moved); never calls an LLM, never blocks git, always
    # exits 0 on internal failure.
    import shlex

    py_exe = shlex.quote(sys.executable.replace("\\", "/")) if sys.executable else "python"
    return (
        f"{BEGIN_MARK}\n"
        "# kimix-repomem lightweight snapshot/outbox hook (no LLM calls, always exits 0)\n"
        f"KIMIX_PY={py_exe}\n"
        'if [ ! -x "$KIMIX_PY" ]; then KIMIX_PY=python; fi\n'
        '"$KIMIX_PY" -m kimix.memory.cli hooks-event "$0" "$@" >/dev/null 2>&1 || true\n'
        f"{END_MARK}\n"
    )


def install_hooks(info: GitRepoInfo) -> list[str]:
    hdir = hooks_dir(info)
    hdir.mkdir(parents=True, exist_ok=True)
    installed: list[str] = []
    for name in HOOK_NAMES:
        hp = hdir / name
        block = _hook_block()
        if hp.exists():
            text = hp.read_text(encoding="utf-8", errors="replace")
            if BEGIN_MARK in text and END_MARK in text:
                continue  # idempotent
            if not text.endswith("\n"):
                text += "\n"
            new_text = text + "\n" + block
        else:
            new_text = "#!/bin/sh\n" + block
        # LF line endings so Git Bash executes hooks reliably on Windows.
        with open(hp, "w", encoding="utf-8", newline="\n") as f:
            f.write(new_text)
        try:
            mode = hp.stat().st_mode
            hp.chmod(mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        installed.append(name)
    return installed


def uninstall_hooks(info: GitRepoInfo) -> list[str]:
    hdir = hooks_dir(info)
    removed: list[str] = []
    for name in HOOK_NAMES:
        hp = hdir / name
        if not hp.exists():
            continue
        text = hp.read_text(encoding="utf-8", errors="replace")
        if BEGIN_MARK not in text or END_MARK not in text:
            continue
        start = text.index(BEGIN_MARK)
        end = text.index(END_MARK, start) + len(END_MARK)
        cleaned = text[:start] + text[end:]
        while "\n\n\n" in cleaned:
            cleaned = cleaned.replace("\n\n\n", "\n\n")
        if cleaned.strip() in ("#!/bin/sh", "#!/bin/sh\n"):
            try:
                hp.unlink()
            except OSError:
                with open(hp, "w", encoding="utf-8", newline="\n") as f:
                    f.write("#!/bin/sh\n")
        else:
            with open(hp, "w", encoding="utf-8", newline="\n") as f:
                f.write(cleaned)
        removed.append(name)
    return removed


def hooks_status(info: GitRepoInfo) -> dict[str, bool]:
    hdir = hooks_dir(info)
    out: dict[str, bool] = {}
    for name in HOOK_NAMES:
        hp = hdir / name
        out[name] = hp.is_file() and BEGIN_MARK in hp.read_text(encoding="utf-8", errors="replace")
    return out


def record_hook_event(store: Store, info: GitRepoInfo, hook_name: str, args: list[str]) -> dict[str, Any]:
    """Deterministic lightweight marker into outbox. Never calls LLM."""
    now = now_iso()
    with store.tx() as c:
        c.execute(
            "INSERT INTO outbox (kind, entity_id, source_hash, payload_json, status, created_at, updated_at) "
            "VALUES ('reproject', ?, NULL, ?, 'pending', ?, ?)",
            (
                hook_name,
                orjson_dump({"hook": hook_name, "args": args[:8], "branch": info.branch}),
                now,
                now,
            ),
        )
    return {"recorded": True, "hook": hook_name}


def read_repomem_config(info: GitRepoInfo) -> dict[str, str]:
    """Read ``<git_common_dir>/repomem/config`` simple ``key=value`` lines.

    Blank lines and ``#`` / ``;`` comments are ignored; keys are lowercased.
    Missing or unreadable config returns ``{}`` and never raises.
    """
    out: dict[str, str] = {}
    try:
        cfg_path = Path(info.git_common_dir) / "repomem" / "config"
        if not cfg_path.is_file():
            return out
        text = cfg_path.read_text(encoding="utf-8", errors="replace")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith(";"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().lower()
            if key:
                out[key] = value.strip()
    except Exception:
        return {}
    return out


def ensure_auto_hooks(info: GitRepoInfo, *, enabled: bool = True) -> list[str]:
    """Idempotently install lightweight hooks unless disabled.

    Respects ``auto_hooks=false`` (case-insensitive, also ``0``/``no``/``off``)
    in ``<git_common_dir>/repomem/config`` and the caller's ``enabled`` flag.
    Existing ``core.hooksPath`` and user hook content are preserved by
    ``install_hooks``.  Never raises on OS/permission errors.
    """
    try:
        if not enabled:
            return []
        cfg = read_repomem_config(info)
        raw_auto = str(cfg.get("auto_hooks", "")).strip().lower()
        if raw_auto in ("false", "0", "no", "off"):
            return []
        try:
            status = hooks_status(info)
        except Exception:
            return []
        if all(bool(status.get(name, False)) for name in HOOK_NAMES):
            return []
        return install_hooks(info)
    except Exception:
        return []


def orjson_dump(obj: Any) -> str:
    import orjson

    return orjson.dumps(obj).decode("utf-8")


def run_hooks_event_cli(argv: list[str]) -> int:
    """Entry point for `python -m kimix.memory.cli hooks-event ...`: always returns 0."""
    from .git_env import probe_git_repo

    try:
        work_dir = os.environ.get("KIMIX_REPOMEM_WORK_DIR") or str(Path.cwd())
        info = probe_git_repo(work_dir)
        hook_arg0 = argv[0] if argv else "unknown"
        hook_name = Path(hook_arg0).name or "unknown"
        store = Store(info.db_path or (info.git_common_dir / "repomem" / "memory.db"))
        try:
            record_hook_event(store, info, hook_name, argv[1:])
        finally:
            store.close()
    except Exception:
        # Git hooks must never fail a commit/checkout.
        pass
    _ = sys
    return 0


__all__ = [
    "HOOK_NAMES",
    "BEGIN_MARK",
    "END_MARK",
    "hooks_dir",
    "install_hooks",
    "uninstall_hooks",
    "hooks_status",
    "read_repomem_config",
    "ensure_auto_hooks",
    "record_hook_event",
    "run_hooks_event_cli",
]
