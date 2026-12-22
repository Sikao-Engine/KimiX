"""Environment reconnaissance cache (Phase 4 §2.1).

Discovers and caches structured project environment facts in
``<work_dir>/.kimix_cache/env_recon.json``:

* ``languages`` — detected primary languages (python, typescript, javascript,
  rust, go, c, cpp, ...).
* ``runtimes`` — versions of python / node / rustc / go / xmake / uv when the
  executable is installed (short 1s probes, graceful degradation).
* ``test_commands`` — ordered discovery: explicit ``.kimix/config.json``
  ``test_commands`` first, then ``uv run pytest``, ``pytest``, ``npm test``,
  ``vitest run``, ``cargo test``, ``go test ./...``, ``xmake test``.
* ``lint_commands`` / ``typecheck_commands`` — ruff check, eslint, cargo
  clippy / mypy, pyright, tsc --noEmit.
* ``format_commands`` — per-extension formatter commands (explicit
  ``format_commands`` overrides detection; else discovered ruff format,
  prettier, gofmt, rustfmt, clang-format). Commands may contain a ``{file}``
  placeholder.
* ``baseline_status`` / ``pre_existing_failures`` — optional cached initial
  smoke-test status so later failure classification can distinguish
  pre-existing failures from regressions.

The cache is invalidated automatically whenever one of the key manifest files
(``pyproject.toml``, ``package.json``, ``Cargo.toml``, ``go.mod``,
``xmake.lua``, ``Makefile``, ``CMakeLists.txt``, ``.kimix/config.json``)
changes its ``(mtime_ns, size)``.

All discovery is synchronous CPU/IO work and must be called off the event loop
(:func:`get_env_recon` wraps :func:`load_env_recon` in
:func:`asyncio.to_thread`).  Windows ``.cmd`` / ``.bat`` executables (e.g.
``npm.cmd``, ``node_modules/.bin/prettier.cmd``) are resolved through
``PATHEXT`` and executed via ``cmd.exe /c``.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import msgspec
import orjson
import pendulum
from msgspec import field as ms_field

from kimi_cli.utils.io import atomic_json_write

CACHE_REL_PATH = Path(".kimix_cache") / "env_recon.json"

#: Manifest files whose (mtime_ns, size) invalidates the cache.
MANIFEST_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "xmake.lua",
    "Makefile",
    "CMakeLists.txt",
    ".kimix/config.json",
)

#: Per-probe timeout for version/executable discovery (seconds).
PROBE_TIMEOUT_SECONDS = 1.0

PYTHON_MARKERS = (
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
    "tox.ini",
    "pytest.ini",
)

_RUNTIME_PROBE_ARGS: dict[str, tuple[str, ...]] = {
    "python": ("--version",),
    "node": ("--version",),
    "rustc": ("--version",),
    "go": ("version",),
    "xmake": ("--version",),
    "uv": ("--version",),
}

_JS_TS_EXTS = {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"}
_C_CPP_EXTS = {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".hxx"}


class EnvRecon(msgspec.Struct):
    """Cached structured environment facts for one work directory."""

    generated_at: str = ""
    manifest_fingerprint: dict[str, list[int] | None] = ms_field(default_factory=dict)
    languages: list[str] = ms_field(default_factory=list)
    runtimes: dict[str, str] = ms_field(default_factory=dict)
    test_commands: list[str] = ms_field(default_factory=list)
    lint_commands: list[str] = ms_field(default_factory=list)
    typecheck_commands: list[str] = ms_field(default_factory=list)
    format_commands: dict[str, str] = ms_field(default_factory=dict)
    baseline_status: str = "unknown"
    pre_existing_failures: list[str] = ms_field(default_factory=list)
    baseline_command: str | None = None
    baseline_checked_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return msgspec.to_builtins(self)

    def format_command_for(self, suffix: str) -> str | None:
        """Return the configured/discovered formatter command for *suffix*."""
        key = suffix.lower()
        if not key.startswith("."):
            key = "." + key
        return self.format_commands.get(key)

    @property
    def primary_test_command(self) -> str | None:
        return self.test_commands[0] if self.test_commands else None

    @property
    def fast_smoke_command(self) -> str | None:
        """The first discovered/configured test command (fast smoke)."""
        return self.primary_test_command


# ── executable discovery (Windows .cmd/.bat aware) ───────────────────────────


def _extra_bin_dirs(work_dir: Path) -> list[Path]:
    dirs: list[Path] = []
    for rel in (
        ".venv/Scripts",
        ".venv/bin",
        "venv/Scripts",
        "venv/bin",
        "node_modules/.bin",
    ):
        candidate = work_dir / rel
        if candidate.is_dir():
            dirs.append(candidate)
    return dirs


def _candidate_names(name: str) -> list[str]:
    if sys.platform == "win32":
        pathext = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
        exts = [ext for ext in pathext.split(";") if ext]
    else:
        exts = []
    names = [name + ext for ext in exts] if exts else []
    names.append(name)
    # Always offer common Windows shim extensions even when PATHEXT is absent.
    if sys.platform == "win32":
        for ext in (".cmd", ".bat", ".exe"):
            cand = name + ext
            if cand not in names:
                names.append(cand)
    return names


def _which_in_dir(directory: Path, name: str) -> str | None:
    for cand_name in _candidate_names(name):
        candidate = directory / cand_name
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return None


def resolve_project_executable(work_dir: str | Path | None, name: str) -> str | None:
    """Resolve *name* to an executable path, honoring project-local bin dirs.

    Searches project-local tool dirs first (``.venv``, ``node_modules/.bin``)
    then ``PATH`` via :func:`shutil.which` (which honors ``PATHEXT`` on
    Windows, so ``npm`` resolves to ``npm.cmd``).  Returns ``None`` when the
    tool is not installed — callers degrade gracefully.
    """
    if not name:
        return None
    raw = str(name).strip().strip('"')
    if not raw:
        return None
    if os.sep in raw or "/" in raw or (os.altsep and os.altsep in raw):
        p = Path(raw)
        if p.is_file():
            return str(p)
        if sys.platform == "win32":
            for ext in (".exe", ".cmd", ".bat", ".com"):
                q = Path(raw + ext)
                if q.is_file():
                    return str(q)
        return None
    if work_dir is not None:
        root = Path(str(work_dir))
        for directory in _extra_bin_dirs(root):
            found = _which_in_dir(directory, raw)
            if found:
                return found
    try:
        found = shutil.which(raw)
    except Exception:
        found = None
    if found:
        return found
    # Bare name fallback for Windows when shutil.which misses shims.
    if sys.platform == "win32":
        for ext in (".cmd", ".bat", ".exe"):
            found = shutil.which(raw + ext)
            if found:
                return found
    return None


def build_exec_argv(executable: str, args: Sequence[str] = ()) -> list[str]:
    """Build a spawn argv for *executable*, wrapping ``.cmd``/``.bat`` shims.

    Windows cannot start a batch file directly with ``CreateProcess``; those
    shims must run through ``cmd.exe /d /c``.
    """
    exe = str(executable)
    if sys.platform == "win32" and exe.lower().endswith((".cmd", ".bat")):
        comspec = os.environ.get("COMSPEC") or "cmd.exe"
        return [comspec, "/d", "/c", exe, *[str(a) for a in args]]
    return [exe, *[str(a) for a in args]]


def _which(name: str, work_dir: Path | None = None) -> str | None:
    """Module-internal executable lookup (monkeypatchable in tests)."""
    return resolve_project_executable(work_dir, name)


# ── manifest fingerprint + cache ─────────────────────────────────────────────


def _manifest_fingerprint(work_dir: Path) -> dict[str, list[int] | None]:
    fingerprint: dict[str, list[int] | None] = {}
    for rel in MANIFEST_FILES:
        p = work_dir / rel
        try:
            if p.is_file():
                st = p.stat()
                fingerprint[rel] = [int(st.st_mtime_ns), int(st.st_size)]
            else:
                fingerprint[rel] = None
        except OSError:
            fingerprint[rel] = None
    return fingerprint


def env_recon_cache_path(work_dir: str | Path) -> Path:
    return Path(str(work_dir)) / CACHE_REL_PATH


def load_cached_env_recon(
    work_dir: str | Path, *, verify_freshness: bool = True
) -> EnvRecon | None:
    """Read the cached recon; ``None`` when missing, corrupt, or stale."""
    path = env_recon_cache_path(work_dir)
    try:
        if not path.is_file():
            return None
        recon = msgspec.json.decode(path.read_bytes(), type=EnvRecon)
    except Exception:
        return None
    if verify_freshness:
        try:
            root = Path(str(work_dir)).resolve()
            if recon.manifest_fingerprint != _manifest_fingerprint(root):
                return None
        except Exception:
            return None
    return recon


def _save_env_recon(work_dir: str | Path, recon: EnvRecon) -> None:
    path = env_recon_cache_path(work_dir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(msgspec.to_builtins(recon), path)
    except Exception:
        # Cache persistence must never break discovery.
        pass


def invalidate_env_recon_cache(work_dir: str | Path) -> None:
    """Remove the cached recon file (tests / explicit refresh)."""
    with contextlib.suppress(OSError):
        env_recon_cache_path(work_dir).unlink()


# ── config helpers ───────────────────────────────────────────────────────────


def _load_project_config(work_dir: Path) -> dict[str, Any]:
    path = work_dir / ".kimix" / "config.json"
    try:
        if not path.is_file():
            return {}
        data = orjson.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _explicit_commands(config: dict[str, Any], *keys: str) -> list[str]:
    """Read a string-or-list command config key into a clean ordered list."""
    out: list[str] = []
    for key in keys:
        raw = config.get(key)
        items: list[Any]
        if isinstance(raw, str):
            items = [raw]
        elif isinstance(raw, (list, tuple)):
            items = list(raw)
        else:
            continue
        for item in items:
            if isinstance(item, str) and item.strip():
                cmd = item.strip()
                if cmd not in out:
                    out.append(cmd)
    return out


def _parse_format_commands(raw: Any) -> dict[str, str]:
    """Normalize explicit ``format_commands`` into ``{".ext": command}``."""
    result: dict[str, str] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            if not isinstance(key, str):
                continue
            ext = key.strip().lower()
            if not ext:
                continue
            if not ext.startswith("."):
                ext = "." + ext
            cmd: str | None = None
            if isinstance(value, str) and value.strip():
                cmd = value.strip()
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        cmd = item.strip()
                        break
            if cmd:
                result[ext] = cmd
    elif isinstance(raw, (list, tuple)):
        generic = next(
            (i.strip() for i in raw if isinstance(i, str) and i.strip()),
            None,
        )
        if generic:
            # A flat list cannot be extension-keyed; expose it for common
            # source extensions so callers can still use it.
            for ext in (".py", ".pyi", ".js", ".jsx", ".ts", ".tsx"):
                result[ext] = generic
    return result


def _package_json(work_dir: Path) -> dict[str, Any]:
    path = work_dir / "package.json"
    try:
        if not path.is_file():
            return {}
        data = orjson.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _has_python_sources(work_dir: Path) -> bool:
    try:
        entries = list(work_dir.iterdir())
    except OSError:
        return False
    for entry in entries:
        try:
            if entry.is_file() and entry.suffix == ".py":
                return True
            if entry.is_dir() and entry.name in ("src", "app", "tests", "test", "lib"):
                if any(entry.glob("*.py")):
                    return True
        except OSError:
            continue
    return False


def _has_c_cpp_sources(work_dir: Path) -> tuple[bool, bool]:
    found_c = False
    found_cpp = False
    try:
        entries = list(work_dir.iterdir())
    except OSError:
        return False, False
    for entry in entries:
        try:
            if entry.is_file() and entry.suffix.lower() in _C_CPP_EXTS:
                if entry.suffix.lower() in (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"):
                    found_cpp = True
                else:
                    found_c = True
            elif entry.is_dir() and entry.name in ("src", "include", "lib"):
                for child in entry.glob("*"):
                    if child.is_file():
                        suffix = child.suffix.lower()
                        if suffix in _C_CPP_EXTS:
                            if suffix in (".cc", ".cpp", ".cxx", ".hpp", ".hh", ".hxx"):
                                found_cpp = True
                            else:
                                found_c = True
        except OSError:
            continue
    return found_c, found_cpp


# ── version probes ───────────────────────────────────────────────────────────


def _probe_version(
    executable: str, args: Sequence[str], *, timeout: float = PROBE_TIMEOUT_SECONDS
) -> str | None:
    """Run ``executable --version`` with a short timeout; ``None`` on failure."""
    if not executable:
        return None
    try:
        result = subprocess.run(
            build_exec_argv(executable, args),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    text = (result.stdout or "").strip() or (result.stderr or "").strip()
    if not text:
        return None
    first = text.splitlines()[0].strip()
    return first or None


def _probe_runtimes(
    work_dir: Path, *, timeout: float = PROBE_TIMEOUT_SECONDS
) -> dict[str, str]:
    runtimes: dict[str, str] = {}
    for name, args in _RUNTIME_PROBE_ARGS.items():
        exe = _which(name, work_dir)
        if exe is None and name == "python":
            exe = sys.executable
        if not exe:
            continue
        version = _probe_version(exe, args, timeout=timeout)
        if version:
            runtimes[name] = version
    return runtimes


# ── discovery ────────────────────────────────────────────────────────────────


def _discover_languages(work_dir: Path) -> list[str]:
    languages: list[str] = []
    present = {rel for rel in MANIFEST_FILES if (work_dir / rel).is_file()}
    pkg = _package_json(work_dir)

    if any((work_dir / m).is_file() for m in PYTHON_MARKERS):
        languages.append("python")
    elif _has_python_sources(work_dir):
        languages.append("python")

    has_node_manifest = "package.json" in present
    has_tsconfig = (work_dir / "tsconfig.json").is_file()
    declared_deps: set[str] = set()
    for section in ("dependencies", "devDependencies", "peerDependencies"):
        deps = pkg.get(section)
        if isinstance(deps, dict):
            declared_deps.update(str(k).lower() for k in deps)
    has_ts_dep = "typescript" in declared_deps
    if has_tsconfig or has_ts_dep:
        languages.append("typescript")
    if has_node_manifest:
        if "typescript" not in languages and not has_tsconfig:
            # Mixed JS/TS repos: detect explicit ts files in common dirs.
            has_ts_file = False
            for sub in ("src", "app", "lib", "test", "tests"):
                d = work_dir / sub
                if d.is_dir():
                    try:
                        if any(d.rglob("*.ts")) or any(d.rglob("*.tsx")):
                            has_ts_file = True
                            break
                    except OSError:
                        pass
            if has_ts_file:
                languages.append("typescript")
        languages.append("javascript")

    if "Cargo.toml" in present:
        languages.append("rust")
    if "go.mod" in present:
        languages.append("go")

    found_c, found_cpp = _has_c_cpp_sources(work_dir)
    if found_c or ("CMakeLists.txt" in present and not found_cpp):
        languages.append("c")
    if found_cpp or ("CMakeLists.txt" in present and not found_c):
        languages.append("cpp")

    # Stable dedupe preserving detection order.
    return list(dict.fromkeys(languages))


def _discover_test_commands(
    work_dir: Path,
    languages: list[str],
    config: dict[str, Any],
    *,
    has_uv: bool,
    has_pytest: bool,
    has_npm: bool,
    has_cargo: bool,
    has_go: bool,
    has_xmake: bool,
) -> list[str]:
    commands = _explicit_commands(config, "test_commands")
    pkg = _package_json(work_dir)
    scripts = pkg.get("scripts") if isinstance(pkg.get("scripts"), dict) else {}

    def add(cmd: str) -> None:
        if cmd not in commands:
            commands.append(cmd)

    if "python" in languages:
        has_pyproject = (work_dir / "pyproject.toml").is_file()
        if has_uv and (has_pyproject or has_pytest):
            add("uv run pytest")
        if has_pytest:
            add("pytest")

    if "javascript" in languages or "typescript" in languages or pkg:
        has_npm_test = isinstance(scripts, dict) and isinstance(scripts.get("test"), str)
        if has_npm and has_npm_test:
            add("npm test")
        has_vitest_config = any(
            (work_dir / name).is_file()
            for name in (
                "vitest.config.ts",
                "vitest.config.js",
                "vitest.config.mts",
                "vitest.config.mjs",
            )
        )
        has_vitest_dep = "vitest" in {
            str(dep).lower()
            for section in ("dependencies", "devDependencies")
            if isinstance(pkg.get(section), dict)
            for dep in pkg[section]
        }
        has_vitest_bin = _which("vitest", work_dir) is not None
        if has_vitest_config or has_vitest_dep or has_vitest_bin:
            add("vitest run")

    if "rust" in languages or (work_dir / "Cargo.toml").is_file():
        if has_cargo:
            add("cargo test")

    if "go" in languages or (work_dir / "go.mod").is_file():
        if has_go:
            add("go test ./...")

    if (work_dir / "xmake.lua").is_file() and has_xmake:
        add("xmake test")

    return commands


def _discover_lint_commands(
    work_dir: Path,
    languages: list[str],
    config: dict[str, Any],
    *,
    has_ruff: bool,
    has_eslint: bool,
    has_cargo: bool,
) -> list[str]:
    commands = _explicit_commands(config, "lint_commands")
    if "python" in languages and has_ruff:
        if "ruff check ." not in commands:
            commands.append("ruff check .")
    if ("javascript" in languages or "typescript" in languages) and has_eslint:
        if "eslint ." not in commands:
            commands.append("eslint .")
    if "rust" in languages and has_cargo:
        if "cargo clippy" not in commands:
            commands.append("cargo clippy")
    return commands


def _discover_typecheck_commands(
    work_dir: Path,
    languages: list[str],
    config: dict[str, Any],
    *,
    has_mypy: bool,
    has_pyright: bool,
    has_tsc: bool,
) -> list[str]:
    commands = _explicit_commands(config, "typecheck_commands")
    if "python" in languages:
        if has_mypy and "mypy ." not in commands:
            commands.append("mypy .")
        if has_pyright and "pyright" not in commands:
            commands.append("pyright")
    if "typescript" in languages and has_tsc:
        if "tsc --noEmit" not in commands:
            commands.append("tsc --noEmit")
    return commands


def _discover_format_commands(
    work_dir: Path,
    languages: list[str],
    config: dict[str, Any],
    *,
    explicit: dict[str, str] | None = None,
) -> dict[str, str]:
    if explicit is None:
        explicit = _parse_format_commands(config.get("format_commands"))
    if explicit:
        return explicit

    result: dict[str, str] = {}
    if "python" in languages and _which("ruff", work_dir):
        result[".py"] = "ruff format {file}"
        result[".pyi"] = "ruff format {file}"

    has_prettier = _which("prettier", work_dir) is not None
    if has_prettier and (
        "javascript" in languages
        or "typescript" in languages
        or (work_dir / "package.json").is_file()
    ):
        for ext in (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".json", ".css", ".md"):
            result.setdefault(ext, "prettier --write {file}")

    if ("go" in languages or (work_dir / "go.mod").is_file()) and _which("gofmt", work_dir):
        result.setdefault(".go", "gofmt -w {file}")

    if ("rust" in languages or (work_dir / "Cargo.toml").is_file()) and _which(
        "rustfmt", work_dir
    ):
        result.setdefault(".rs", "rustfmt {file}")

    if ("c" in languages or "cpp" in languages) and _which("clang-format", work_dir):
        for ext in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".hh", ".hxx"):
            result.setdefault(ext, "clang-format -i {file}")

    return result


def discover_env_recon(
    work_dir: str | Path,
    *,
    probe_versions: bool = True,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> EnvRecon:
    """Discover environment facts synchronously (off-loop friendly).

    Never raises for missing tools: absent executables simply contribute no
    commands / runtime version.  *probe_versions=False* skips the version
    subprocesses (used by hot paths such as the post-edit formatter lookup).
    """
    root = Path(str(work_dir)).resolve()
    config = _load_project_config(root)
    fingerprint = _manifest_fingerprint(root)

    languages = _discover_languages(root)

    # Availability checks are PATH/manifest probes (no subprocess on POSIX;
    # shutil.which is a pure lookup on Windows too).
    has_uv = _which("uv", root) is not None
    has_pytest = _which("pytest", root) is not None
    has_npm = _which("npm", root) is not None
    has_cargo = _which("cargo", root) is not None
    has_go = _which("go", root) is not None
    has_xmake = _which("xmake", root) is not None
    has_ruff = _which("ruff", root) is not None
    has_eslint = _which("eslint", root) is not None
    has_mypy = _which("mypy", root) is not None
    has_pyright = _which("pyright", root) is not None
    has_tsc = _which("tsc", root) is not None

    test_commands = _discover_test_commands(
        root,
        languages,
        config,
        has_uv=has_uv,
        has_pytest=has_pytest,
        has_npm=has_npm,
        has_cargo=has_cargo,
        has_go=has_go,
        has_xmake=has_xmake,
    )
    lint_commands = _discover_lint_commands(
        root,
        languages,
        config,
        has_ruff=has_ruff,
        has_eslint=has_eslint,
        has_cargo=has_cargo,
    )
    typecheck_commands = _discover_typecheck_commands(
        root,
        languages,
        config,
        has_mypy=has_mypy,
        has_pyright=has_pyright,
        has_tsc=has_tsc,
    )
    format_commands = _discover_format_commands(root, languages, config)
    runtimes = _probe_runtimes(root, timeout=timeout) if probe_versions else {}

    try:
        generated_at = pendulum.now("UTC").isoformat()
    except Exception:
        generated_at = ""

    # Preserve an existing baseline status recorded for the same manifest state.
    baseline_status = "unknown"
    pre_existing_failures: list[str] = []
    baseline_command: str | None = None
    baseline_checked_at: str | None = None
    previous = load_cached_env_recon(root)
    if previous is not None:
        baseline_status = previous.baseline_status
        pre_existing_failures = list(previous.pre_existing_failures)
        baseline_command = previous.baseline_command
        baseline_checked_at = previous.baseline_checked_at

    return EnvRecon(
        generated_at=generated_at,
        manifest_fingerprint=fingerprint,
        languages=languages,
        runtimes=runtimes,
        test_commands=test_commands,
        lint_commands=lint_commands,
        typecheck_commands=typecheck_commands,
        format_commands=format_commands,
        baseline_status=baseline_status,
        pre_existing_failures=pre_existing_failures,
        baseline_command=baseline_command,
        baseline_checked_at=baseline_checked_at,
    )


def load_env_recon(
    work_dir: str | Path,
    *,
    refresh: bool = False,
    probe_versions: bool = True,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> EnvRecon:
    """Return the cached recon when fresh, else discover + cache it (sync)."""
    if not refresh:
        cached = load_cached_env_recon(work_dir)
        if cached is not None:
            return cached
    recon = discover_env_recon(work_dir, probe_versions=probe_versions, timeout=timeout)
    _save_env_recon(work_dir, recon)
    return recon


async def get_env_recon(
    work_dir: str | Path,
    *,
    refresh: bool = False,
    probe_versions: bool = True,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> EnvRecon:
    """Async entry point: runs :func:`load_env_recon` off the event loop."""
    return await asyncio.to_thread(
        load_env_recon,
        work_dir,
        refresh=refresh,
        probe_versions=probe_versions,
        timeout=timeout,
    )


# ── baseline status cache ────────────────────────────────────────────────────

BASELINE_STATUSES = ("unknown", "green", "pre_existing_failures")


def record_baseline_status(
    work_dir: str | Path,
    status: str,
    *,
    pre_existing_failures: Sequence[str] = (),
    command: str | None = None,
    session: Any | None = None,
) -> EnvRecon:
    """Record (and persist) the cached initial smoke-test status.

    *status* is one of ``"unknown"``, ``"green"``,
    ``"pre_existing_failures"``.  When *session* is given, its work directory
    wins when *work_dir* is falsy.  Never raises on cache-write failures.
    """
    if status not in BASELINE_STATUSES:
        status = "unknown"
    root = Path(str(work_dir))
    recon = load_cached_env_recon(root)
    if recon is None:
        # Build without version probes first so recording baseline status stays
        # cheap; keep any existing cached fields when present.
        recon = discover_env_recon(root, probe_versions=False)
    recon.baseline_status = status
    recon.pre_existing_failures = [
        str(item) for item in pre_existing_failures if str(item).strip()
    ]
    recon.baseline_command = command
    try:
        recon.baseline_checked_at = pendulum.now("UTC").isoformat()
    except Exception:
        recon.baseline_checked_at = None
    _save_env_recon(root, recon)
    return recon


async def aget_env_recon(work_dir: str | Path, **kwargs: Any) -> EnvRecon:
    """Backward/utility alias for :func:`get_env_recon`."""
    return await get_env_recon(work_dir, **kwargs)


__all__ = [
    "BASELINE_STATUSES",
    "CACHE_REL_PATH",
    "EnvRecon",
    "MANIFEST_FILES",
    "PROBE_TIMEOUT_SECONDS",
    "build_exec_argv",
    "discover_env_recon",
    "env_recon_cache_path",
    "get_env_recon",
    "invalidate_env_recon_cache",
    "load_cached_env_recon",
    "load_env_recon",
    "record_baseline_status",
    "resolve_project_executable",
]
