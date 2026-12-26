"""Hard Git-only gate, repository identity, snapshots, and git diff helpers."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import xxhash

from .constants import (
    GIT_ENV,
    GIT_TIMEOUT_SECONDS,
    MAX_FILE_BYTES,
    MAX_SNAPSHOT_FILES,
)
from .errors import NotAGitRepoError, NotFoundError, ValidationError
from .models import GitRepoInfo
from .paths import coerce_local_path, normalize_repo_path


def run_git(
    args: list[str],
    cwd: Any,
    *,
    timeout: float = GIT_TIMEOUT_SECONDS,
    input_bytes: bytes | None = None,
) -> tuple[int, bytes, bytes]:
    """Run git with hardened non-interactive env. Never raises on non-zero exit.

    ``cwd`` accepts str/Path/os.PathLike and KAOS path objects.
    """
    env = dict(os.environ)
    env.update(GIT_ENV)
    argv = ["git", "-c", "core.quotepath=false", *args]
    try:
        proc = subprocess.run(
            argv,
            cwd=str(coerce_local_path(cwd)),
            env=env,
            input=input_bytes,
            stdin=None if input_bytes is not None else subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        return int(proc.returncode), bytes(proc.stdout), bytes(proc.stderr)
    except FileNotFoundError as exc:
        raise NotAGitRepoError("git executable not found on PATH") from exc
    except subprocess.TimeoutExpired:
        return -1, b"", f"git timed out after {timeout}s".encode("utf-8")
    except OSError as exc:
        return -1, b"", str(exc).encode("utf-8", "replace")


def _decode(b: bytes) -> str:
    return b.decode("utf-8", errors="replace")


def _parse_git_path(raw: str, work_dir: Path) -> Path:
    s = raw.strip()
    # MSYS-style '/d/foo/bar' defense (native git normally prints 'D:/foo/bar').
    if os.name == "nt" and len(s) >= 3 and s[0] == "/" and s[2] == "/" and s[1].isalpha():
        s = f"{s[1].upper()}:/{s[3:]}"
    p = Path(s)
    if not p.is_absolute():
        p = work_dir / p
    return p.resolve()


def canonical_remote_url(url: str) -> str:
    """Canonicalize git remote URL to lowercase host[:port]/org/repo without credentials."""
    s = url.strip()
    if not s:
        return ""
    # SCP-like: git@host:org/repo(.git) or user@host:port/org/repo
    if "://" not in s and "@" in s and ":" in s.split("@", 1)[1]:
        host_part, path_part = s.split("@", 1)[1].split(":", 1)
        # IPv6 literal bracket host
        if host_part.startswith("["):
            host = host_part.split("]")[0].lower() + "]"
            rest_port = host_part[len(host):]
            if rest_port.startswith(":") and rest_port[1:] not in ("", "22"):
                host = f"{host}:{rest_port[1:]}"
        else:
            hp = host_part.lower()
            if hp.endswith(":22"):
                hp = hp[:-3]
            host = hp
        path = path_part
    else:
        stripped = s
        if "://" in stripped:
            scheme, rest = stripped.split("://", 1)
            _ = scheme
            if "/" not in rest:
                host_port = rest
                path = ""
            else:
                host_port, path = rest.split("/", 1)
            host_port = host_port.rsplit("@", 1)[-1]  # strip userinfo
            host = host_port.lower()
            if host.endswith(":22") or host.endswith(":443"):
                host = host[:-3] if host.endswith(":22") else host[:-4]
        else:
            return s.removesuffix(".git").strip("/").lower()
    path = path.strip().removesuffix("/").removesuffix(".git").strip("/")
    path_l = path.lower()
    return f"{host}/{path_l}" if path_l else host


def compute_repo_id(root: Path, git_common_dir: Path) -> tuple[str, str | None]:
    """Return (repo_id, remote_url_or_none). Never uses local absolute path."""
    rc, out, _ = run_git(["remote", "get-url", "origin"], root)
    remote_url: str | None = None
    if rc == 0 and out.strip():
        remote_url = _decode(out).strip().splitlines()[0].strip()
    else:
        rc2, remotes_out, _ = run_git(["remote"], root)
        if rc2 == 0 and remotes_out.strip():
            names = sorted(x.strip() for x in _decode(remotes_out).splitlines() if x.strip())
            if names:
                rc3, u_out, _ = run_git(["remote", "get-url", names[0]], root)
                if rc3 == 0 and u_out.strip():
                    remote_url = _decode(u_out).strip().splitlines()[0].strip()
    if remote_url:
        canon = canonical_remote_url(remote_url)
        if canon:
            return "repo_" + xxhash.xxh128_hexdigest(canon.encode("utf-8")), remote_url
    rc4, roots_out, _ = run_git(["rev-list", "--max-parents=0", "HEAD"], root)
    if rc4 == 0 and roots_out.strip():
        shas = sorted(s for s in _decode(roots_out).split() if s)
        if shas:
            payload = "root:" + "\n".join(shas)
            return "repo_" + xxhash.xxh128_hexdigest(payload.encode("utf-8")), None
    # Unborn repo with no remote: provisional id replaced by stable DB-persisted id on open.
    _ = git_common_dir
    return "repo_unborn_pending", None


def current_branch(root: Path) -> str | None:
    rc, out, _ = run_git(["symbolic-ref", "--quiet", "--short", "HEAD"], root)
    if rc == 0 and out.strip():
        return _decode(out).strip()
    return None  # detached HEAD or unborn


def head_commit_sha(root: Path) -> str | None:
    rc, out, _ = run_git(["rev-parse", "--verify", "HEAD"], root)
    if rc == 0 and out.strip():
        return _decode(out).strip()
    return None


def probe_git_repo(work_dir: Any) -> GitRepoInfo:
    """Hard Git-only gate. Zero disk side effects on rejection.

    Rejects non-existent directories, non-git directories, bare repositories,
    and corrupt .git metadata with NotAGitRepoError.  ``work_dir`` may be a
    ``str``, ``Path``, ``os.PathLike`` or a KAOS path object (the CLI passes a
    ``KaosPath`` for ``session.work_dir``).
    """
    wd = coerce_local_path(work_dir).resolve()
    work_dir = wd
    if not wd.exists() or not wd.is_dir():
        raise NotAGitRepoError(f"Directory does not exist: {work_dir}")
    args = [
        "-C",
        str(wd),
        "rev-parse",
        "--is-inside-work-tree",
        "--is-bare-repository",
        "--path-format=absolute",
        "--show-toplevel",
        "--git-dir",
        "--git-common-dir",
    ]
    rc, out, err = run_git(args, wd)
    lines: list[str] = []
    if rc == 0:
        lines = [ln.strip() for ln in _decode(out).splitlines() if ln.strip()]
    if rc != 0 or len(lines) != 5:
        # Compatibility fallback for Git < 2.31 without --path-format=absolute.
        rc2, out2, err2 = run_git(
            [
                "-C",
                str(wd),
                "rev-parse",
                "--is-inside-work-tree",
                "--is-bare-repository",
                "--show-toplevel",
                "--git-dir",
                "--git-common-dir",
            ],
            wd,
        )
        if rc2 != 0:
            raise NotAGitRepoError(
                f"RepoMem is only supported inside an initialized Git repository: {work_dir}",
                stderr=_decode(err or err2).strip()[:300],
            )
        lines = [ln.strip() for ln in _decode(out2).splitlines() if ln.strip()]
        if len(lines) < 5:
            raise NotAGitRepoError(f"Could not read git repository metadata for {work_dir}")
        inside, bare, top_s, gd_s, gcd_s = lines[:5]
        root = _parse_git_path(top_s, wd)
        git_dir = _parse_git_path(gd_s, wd)
        git_common = _parse_git_path(gcd_s, wd)
    else:
        inside, bare, top_s, gd_s, gcd_s = lines[:5]
        root = _parse_git_path(top_s, wd)
        git_dir = _parse_git_path(gd_s, wd)
        git_common = _parse_git_path(gcd_s, wd)
    if inside.lower() != "true":
        raise NotAGitRepoError(f"Not inside a Git work tree: {work_dir}")
    if bare.lower() == "true":
        raise NotAGitRepoError(f"Bare repositories are not supported: {work_dir}")
    if not root.is_dir() or not git_common.exists():
        raise NotAGitRepoError(f"Git repository metadata is missing or corrupt: {work_dir}")
    repo_id, remote_url = compute_repo_id(root, git_common)
    branch = current_branch(root)
    head_sha = head_commit_sha(root)
    wt_hex = xxhash.xxh128_hexdigest(str(git_dir).encode("utf-8"))
    return GitRepoInfo(
        work_dir=wd,
        root=root,
        git_dir=git_dir,
        git_common_dir=git_common,
        is_bare=False,
        repo_id=repo_id,
        branch=branch,
        head_sha=head_sha,
        worktree_id="wt_" + wt_hex,
        remote_url=remote_url,
        db_path=git_common / "repomem" / "memory.db",
    )


def default_db_path(info: GitRepoInfo) -> Path:
    return info.git_common_dir / "repomem" / "memory.db"


def read_worktree_file_bytes(root: Path, rel_path: str) -> bytes | None:
    """Read a repo-relative file safely, capping at MAX_FILE_BYTES (stat fallback)."""
    try:
        norm = normalize_repo_path(rel_path)
    except ValidationError:
        return None
    p = root / Path(*norm.split("/"))
    try:
        if not p.is_file():
            return None
        resolved = p.resolve()
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            return None
        st = p.stat()
        if st.st_size > MAX_FILE_BYTES:
            stat_fp = f"stat:{st.st_size}:{st.st_mtime_ns}".encode("ascii")
            return stat_fp
        return p.read_bytes()
    except OSError:
        return None


def file_text_from_bytes(data: bytes) -> str:
    if b"\x00" in data[:8192]:
        return ""  # binary file: no line anchoring
    return data.decode("utf-8", errors="replace")


def tree_hash_for_commit(root: Path, sha: str) -> str:
    rc, out, _ = run_git(["rev-parse", f"{sha}^{{tree}}"], root)
    if rc == 0 and out.strip():
        return _decode(out).strip()
    return ""


def worktree_porcelain_paths(root: Path) -> list[tuple[str, str]]:
    """Return sorted [(posix_path, status_flag)] from git status --porcelain=v1 -z -uall."""
    # Store renames as a deletion and an addition so the overlay masks the old path.
    rc, out, err = run_git(
        ["status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all"],
        root,
    )
    if rc != 0:
        raise ValidationError(f"Cannot snapshot Git worktree: {_decode(err).strip()[:300]}")
    tokens = out.split(b"\x00")
    items: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok:
            i += 1
            continue
        raw = tok.decode("utf-8", errors="replace")
        if len(raw) < 4:
            i += 1
            continue
        xy = raw[:2]
        path = raw[3:].replace("\\", "/")
        items.append((path, xy))
        i += 1
    items.sort(key=lambda kv: kv[0])
    return items


def snapshot_worktree(
    info: GitRepoInfo,
    store_any: Any = None,
    *,
    full: bool = True,
    scope_paths: list[str] | None = None,
) -> dict[str, Any]:
    """Create or reuse a content-addressed snapshot row for worktree or HEAD.

    If clean worktree -> commit snapshot 'commit:<sha>'. If dirty -> 'ws:<hash>'.
    Caches changed file bytes into snapshot_files (via store_any) for later diffs.
    """
    root = info.root
    head_sha = head_commit_sha(root)
    branch = current_branch(root)
    porcelain = worktree_porcelain_paths(root)
    if scope_paths is not None:
        allowed = set(scope_paths)
        porcelain = [kv for kv in porcelain if kv[0] in allowed]
    if not porcelain and head_sha:
        tree_hash = tree_hash_for_commit(root, head_sha)
        return {
            "snapshot_id": f"commit:{head_sha}",
            "kind": "commit",
            "commit_sha": head_sha,
            "base_commit_sha": head_sha,
            "branch": branch,
            "worktree_id": info.worktree_id,
            "tree_hash": tree_hash,
        }
    if not head_sha and not porcelain:
        # Unborn repo with zero files: deterministic content-addressed ws id.
        th = xxhash.xxh128_hexdigest(b"unborn-empty")
        return {
            "snapshot_id": "ws:" + th,
            "kind": "worktree",
            "commit_sha": None,
            "base_commit_sha": None,
            "branch": branch,
            "worktree_id": info.worktree_id,
            "tree_hash": th,
        }
    entries: list[tuple[str, str, str]] = []
    file_blobs: list[tuple[str, bytes | None]] = []
    if len(porcelain) > MAX_SNAPSHOT_FILES:
        raise ValidationError(f"Worktree snapshot exceeds {MAX_SNAPSHOT_FILES} changed files")
    for rel_path, flag in porcelain:
        data = read_worktree_file_bytes(root, rel_path)
        fh = xxhash.xxh128_hexdigest(data) if data is not None else "deleted"
        entries.append((rel_path, flag, fh))
        file_blobs.append((rel_path, data))
    canon = "\n".join(f"{p}\t{st}\t{h}" for p, st, h in entries)
    payload = f"base={head_sha or 'UNBORN'}|branch={branch or ''}\n{canon}"
    th = xxhash.xxh128_hexdigest(payload.encode("utf-8", errors="replace"))
    return {
        "snapshot_id": "ws:" + th,
        "kind": "worktree",
        "commit_sha": None,
        "base_commit_sha": head_sha,
        "branch": branch,
        "worktree_id": info.worktree_id,
        "tree_hash": th,
        "file_blobs": file_blobs,
    }


def single_file_worktree_snapshot(info: GitRepoInfo, rel_path: str) -> dict[str, Any]:
    """Fast lazy file-scoped snapshot for read-only reverse_lookup on dirty worktree."""
    norm = normalize_repo_path(rel_path)
    head_sha = head_commit_sha(info.root)
    data = read_worktree_file_bytes(info.root, norm)
    fh = xxhash.xxh128_hexdigest(data) if data is not None else "deleted"
    th = xxhash.xxh128_hexdigest(
        f"file-snap|base={head_sha or 'UNBORN'}|{norm}|{fh}".encode("utf-8")
    )
    return {
        "snapshot_id": "ws:" + th,
        "kind": "worktree",
        "commit_sha": None,
        "base_commit_sha": head_sha,
        "branch": info.branch,
        "worktree_id": info.worktree_id,
        "tree_hash": th,
        "file_blobs": [(norm, data)],
    }


def resolve_commit_sha(root: Path, rev: str) -> str:
    sha_in = rev.removeprefix("commit:")
    rc, out, _ = run_git(["rev-parse", "--verify", "--end-of-options", f"{sha_in}^{{commit}}"], root)
    if rc != 0 or not out.strip():
        raise NotFoundError(f"Git revision not found or unreachable: {rev}")
    return _decode(out).strip()


def snapshot_for_rev(info: GitRepoInfo, rev: str, store_any: Any = None) -> dict[str, Any]:
    """Resolve rev ('worktree', commit:sha, ws:hash, branch/tag/sha) to a snapshot dict."""
    rev_s = (rev or "worktree").strip()
    if rev_s in ("worktree", "WORKTREE", "."):
        snap = snapshot_worktree(info, store_any, full=True)
    elif rev_s.startswith("ws:"):
        row = store_any.get_snapshot_row(rev_s) if store_any is not None else None
        if row is None:
            raise NotFoundError(f"Worktree snapshot not found in DB: {rev_s}")
        snap = row
    else:
        sha = resolve_commit_sha(info.root, rev_s)
        snap = {
            "snapshot_id": f"commit:{sha}",
            "kind": "commit",
            "commit_sha": sha,
            "base_commit_sha": sha,
            "branch": info.branch,
            "worktree_id": info.worktree_id,
            "tree_hash": tree_hash_for_commit(info.root, sha),
        }
    if store_any is not None:
        store_any.upsert_snapshot(snap, repo_id=info.repo_id, file_blobs=snap.get("file_blobs"))
    return snap


def _snapshot_bytes(
    info: GitRepoInfo,
    snapshot: dict[str, Any],
    norm: str,
    store: Any,
) -> bytes | None:
    """Resolve a frozen overlay against its original base, never the live checkout."""
    if snapshot["kind"] == "worktree":
        if store is not None:
            entry = store.snapshot_file_entry(snapshot["snapshot_id"], norm)
            if entry is not None:
                return entry[0]
        for path, data in snapshot.get("file_blobs", ()):
            if path == norm:
                return data
    sha = snapshot.get("commit_sha") or snapshot.get("base_commit_sha")
    if not sha:
        return None
    rc, out, _ = run_git(["cat-file", "blob", f"{sha}:{norm}"], info.root)
    return out if rc == 0 else None


def file_text_at_snapshot(
    info: GitRepoInfo,
    snapshot: dict[str, Any],
    rel_path: str,
    store_any: Any = None,
) -> str | None:
    data = _snapshot_bytes(info, snapshot, normalize_repo_path(rel_path), store_any)
    return file_text_from_bytes(data) if data is not None else None


def changed_files_at_snapshots(
    info: GitRepoInfo, base: dict[str, Any], target: dict[str, Any], store: Any,
) -> list[dict[str, Any]]:
    """Compare saved worktrees by applying both overlays to the Git tree diff."""
    if base["snapshot_id"] == target["snapshot_id"]:
        return []
    paths = {
        path for (path,) in store.conn.execute(
            "SELECT path FROM snapshot_files WHERE snapshot_id IN (?, ?)",
            (base["snapshot_id"], target["snapshot_id"]),
        )
    }
    a, b = base.get("base_commit_sha"), target.get("base_commit_sha")
    changes = []
    if a and b and a != b:
        for change in changed_files_between(info, a, b):
            if change["path"] in paths or change.get("old_path") in paths:
                paths.add(change["path"])
                if change.get("old_path"):
                    paths.add(change["old_path"])
            else:
                changes.append(change)
    elif bool(a) != bool(b):
        rc, out, _ = run_git(["ls-tree", "-rz", "--name-only", a or b], info.root)
        if rc:
            raise NotFoundError("Cannot read snapshot base tree")
        paths.update(_decode(p) for p in out.split(b"\0") if p)
    for path in paths:
        before = _snapshot_bytes(info, base, path, store)
        after = _snapshot_bytes(info, target, path, store)
        if before != after:
            status = "A" if before is None else ("D" if after is None else "M")
            changes.append({"path": path, "status": status})
    return sorted(changes, key=lambda change: change["path"])


def changed_files_between(
    info: GitRepoInfo,
    base_rev: str,
    target_rev: str = "worktree",
) -> list[dict[str, Any]]:
    """List changed files with rename status between base rev and target rev.

    Returns sorted list of {path, old_path (optional), status: A|M|D|R}.
    """
    base_s = (base_rev or "HEAD").strip()
    target_s = (target_rev or "worktree").strip()
    args: list[str]
    extra_untracked = False
    if target_s in ("worktree", "WORKTREE"):
        if base_s.startswith("commit:"):
            base_spec = base_s.removeprefix("commit:")
        elif base_s.startswith("ws:"):
            # Diff against the worktree snapshot's base commit, then include all dirty files.
            base_spec = base_s
        else:
            base_spec = base_s
        args = ["-c", "core.autocrlf=false", "diff", "-M", "--name-status", "-z", base_spec]
        extra_untracked = True
    else:
        base_commit = (
            base_s.removeprefix("commit:")
            if base_s.startswith("commit:")
            else base_s
        )
        target_commit = (
            target_s.removeprefix("commit:")
            if target_s.startswith("commit:")
            else target_s
        )
        args = ["-c", "core.autocrlf=false", "diff", "-M", "--name-status", "-z", base_commit, target_commit]
    rc, out, _ = run_git(args, info.root)
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    if rc == 0:
        tokens = [t for t in out.split(b"\x00") if t]
        i = 0
        while i < len(tokens):
            status_tok = tokens[i].decode("ascii", errors="replace")
            code = status_tok[:1]
            if code in ("R", "C"):
                if i + 2 >= len(tokens):
                    break
                old_p = tokens[i + 1].decode("utf-8", errors="replace").replace("\\", "/")
                new_p = tokens[i + 2].decode("utf-8", errors="replace").replace("\\", "/")
                results.append({"path": new_p, "old_path": old_p, "status": "R"})
                seen.add(new_p)
                i += 3
                continue
            if i + 1 >= len(tokens):
                break
            p = tokens[i + 1].decode("utf-8", errors="replace").replace("\\", "/")
            st = code if code in ("A", "M", "D") else "M"
            results.append({"path": p, "status": st})
            seen.add(p)
            i += 2
    elif base_s.startswith("ws:"):
        # Unresolvable ws base in pure git: fall back to worktree porcelain.
        for p, st in worktree_porcelain_paths(info.root):
            code = "A" if "?" in st or "A" in st else ("D" if "D" in st else "M")
            if p not in seen:
                results.append({"path": p, "status": code})
                seen.add(p)
    if extra_untracked:
        rc2, u_out, _ = run_git(["ls-files", "--others", "--exclude-standard", "-z"], info.root)
        if rc2 == 0:
            for tok in u_out.split(b"\x00"):
                if not tok:
                    continue
                p = tok.decode("utf-8", errors="replace").replace("\\", "/")
                if p not in seen:
                    results.append({"path": p, "status": "A"})
                    seen.add(p)
    results.sort(key=lambda d: str(d["path"]))
    return results


def default_base_rev(info: GitRepoInfo) -> str:
    """Default base rev for /distill: HEAD if dirty, else HEAD~1 when it exists, else HEAD/unborn."""
    if info.head_sha is None:
        return "UNBORN"
    porcelain = worktree_porcelain_paths(info.root)
    if porcelain:
        return info.head_sha
    rc, _out, _ = run_git(["rev-parse", "--verify", "HEAD~1"], info.root)
    if rc == 0:
        return f"{info.head_sha}~1"
    return info.head_sha


def patch_id_for_rev(root: Path, rev: str) -> str | None:
    rc, diff_out, _ = run_git(["diff", f"{rev}^", rev], root)
    if rc != 0 or not diff_out:
        return None
    rc2, out2, _ = run_git(["patch-id", "--stable"], root, input_bytes=diff_out)
    if rc2 == 0 and out2.strip():
        return _decode(out2).split()[0]
    return None


def resolve_rebase_equivalent(root: Path, old_sha: str) -> str | None:
    """Best-effort mapping of a missing/rebased commit SHA onto a current commit."""
    # 1) Find branch tips containing equivalent patch-id among recent commits.
    old_pid = patch_id_for_rev(root, old_sha)
    old_tree_rc, old_tree_out, _ = run_git(["rev-parse", f"{old_sha}^{{tree}}"], root)
    old_tree = _decode(old_tree_out).strip() if old_tree_rc == 0 else ""
    rc, log_out, _ = run_git(["log", "--all", "--max-count=200", "--format=%H%x09%T"], root)
    if rc != 0 or not log_out:
        return None
    candidates: list[str] = []
    tree_matches: list[str] = []
    for line in _decode(log_out).splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 2:
            candidates.append(parts[0])
            if old_tree and parts[1] == old_tree:
                tree_matches.append(parts[0])
    if tree_matches:
        return tree_matches[0]
    if old_pid:
        for sha in candidates[:80]:
            if patch_id_for_rev(root, sha) == old_pid:
                return sha
    return None
