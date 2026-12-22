"""Config-gated deterministic post-edit formatter (Phase 4 §2.3 item 4).

Opt-in by configuration (disabled by default to prevent surprising diffs):

* ``.kimix/config.json`` (or session ``config_json``)::

      {"auto_format": true, "format_commands": {".py": "ruff format {file}"}}

  or nested under ``edit``: ``{"edit": {"auto_format": true}}``.
  Presence of an explicit non-empty ``format_commands`` mapping also enables
  formatting (it is itself the opt-in).
* When no explicit ``format_commands`` is configured, the discovered
  per-extension formatters from :mod:`kimi_cli.repo.env_recon` are used
  (ruff format, prettier, gofmt, rustfmt, clang-format).

The formatter runs ONLY on the newly edited file, with a bounded 5 s timeout,
inside a worker thread (:func:`asyncio.to_thread`), and every failure is
isolated: a missing binary, non-zero exit, timeout or unparsable result never
turns a committed edit into an error.  When the formatter produces output
that no longer parses (``parse_check.source_parses``) the file is reverted to
the pre-format text.
"""

from __future__ import annotations

import asyncio
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import orjson

from kimi_cli.repo.env_recon import (
    _parse_format_commands,
    build_exec_argv,
    discover_env_recon,
    load_cached_env_recon,
    resolve_project_executable,
)
from kimi_cli.tools.file.parse_check import source_parses
from kimi_cli.utils.io import atomic_write_text_async
from kimi_cli.tools.file.utils import is_local_kaos

#: Hard timeout for one formatter invocation (seconds).
DEFAULT_FORMAT_TIMEOUT = 5.0


@dataclass(slots=True)
class FormatOutcome:
    """Result of a post-edit formatting attempt."""

    enabled: bool = False
    applied: bool = False
    changed: bool = False
    formatted_text: str | None = None
    formatter: str | None = None
    note: str | None = None
    error: str | None = None


def _read_project_config(work_dir: str | Path | None) -> dict[str, Any]:
    if work_dir is None:
        return {}
    path = Path(str(work_dir)) / ".kimix" / "config.json"
    try:
        if not path.is_file():
            return {}
        data = orjson.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def resolve_format_config(session: Any | None, work_dir: str | Path | None) -> dict[str, Any]:
    """Merge project ``.kimix/config.json`` with session ``config_json``."""
    merged = dict(_read_project_config(work_dir))
    session_cfg: Any = None
    try:
        if session is not None:
            custom = getattr(session, "custom_config", None)
            if isinstance(custom, dict):
                session_cfg = custom.get("config_json")
    except Exception:
        session_cfg = None
    if isinstance(session_cfg, dict):
        for key, value in session_cfg.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
    return merged


def is_auto_format_enabled(session: Any | None, work_dir: str | Path | None) -> bool:
    """Return True when post-edit formatting is opted-in for this session/repo."""
    try:
        cfg = resolve_format_config(session, work_dir)
    except Exception:
        return False
    edit_cfg = cfg.get("edit") if isinstance(cfg.get("edit"), dict) else {}
    if isinstance(edit_cfg, dict) and "auto_format" in edit_cfg:
        return bool(edit_cfg.get("auto_format"))
    if "auto_format" in cfg:
        return bool(cfg.get("auto_format"))
    fmt_cfg = cfg.get("format_commands")
    if fmt_cfg is None and isinstance(edit_cfg, dict):
        fmt_cfg = edit_cfg.get("format_commands")
    if fmt_cfg is not None:
        try:
            if _parse_format_commands(fmt_cfg):
                return True
        except Exception:
            pass
    return False


def resolve_format_command(
    session: Any | None, work_dir: str | Path | None, file_path: str | Path
) -> str | None:
    """Resolve the formatter command template for *file_path* (or ``None``)."""
    suffix = Path(str(file_path)).suffix.lower()
    if not suffix:
        return None
    try:
        cfg = resolve_format_config(session, work_dir)
    except Exception:
        cfg = {}
    edit_cfg = cfg.get("edit") if isinstance(cfg.get("edit"), dict) else {}
    explicit_raw = cfg.get("format_commands")
    if explicit_raw is None and isinstance(edit_cfg, dict):
        explicit_raw = edit_cfg.get("format_commands")
    if explicit_raw is not None:
        parsed = _parse_format_commands(explicit_raw)
        return parsed.get(suffix)
    # Discovered fallback (no version subprocesses: hot path).
    try:
        cached = load_cached_env_recon(work_dir) if work_dir is not None else None
        env = cached or (
            discover_env_recon(work_dir, probe_versions=False)
            if work_dir is not None
            else None
        )
        if env is not None:
            return env.format_command_for(suffix)
    except Exception:
        return None
    return None


def build_formatter_argv(
    work_dir: str | Path, template: str, file_path: str | Path
) -> tuple[list[str], str] | None:
    """Build ``(argv, formatter_name)`` from a command template.

    ``{file}`` in any token is replaced with the absolute file path; when the
    template has no placeholder the path is appended.  Returns ``None`` when
    the formatter executable cannot be resolved (graceful degradation).
    """
    text = (template or "").strip()
    if not text:
        return None
    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()
    if not tokens:
        return None
    file_str = str(file_path)
    substituted: list[str] = []
    replaced = False
    for token in tokens:
        if "{file}" in token:
            substituted.append(token.replace("{file}", file_str))
            replaced = True
        else:
            substituted.append(token)
    if not replaced:
        substituted.append(file_str)
    executable_token = substituted[0]
    root = Path(str(work_dir)).resolve() if work_dir is not None else None
    exe = resolve_project_executable(root, executable_token)
    if exe is None and root is not None:
        candidate = Path(executable_token)
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_file():
            exe = str(candidate)
    if exe is None:
        return None
    argv = build_exec_argv(exe, substituted[1:])
    name = Path(executable_token).stem or executable_token
    return argv, name


def _run_formatter_sync(
    work_dir: str | Path,
    argv: list[str],
    file_path: str,
    *,
    timeout: float,
) -> tuple[int, str, str, str | None, bool]:
    """Run the formatter and read back the file (off-loop worker).

    Returns ``(returncode, stdout, stderr, read_text, parse_ok)``.
    """
    result = subprocess.run(
        argv,
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    read_text: str | None = None
    parse_ok = True
    try:
        # Read raw bytes so CRLF/LF byte-for-byte matches the on-disk file
        # (universal-newline decoding would misreport the file size in write).
        read_text = Path(file_path).read_bytes().decode("utf-8", errors="replace")
        parse_ok = source_parses(read_text, file_path)
    except OSError:
        read_text = None
    return result.returncode, result.stdout or "", result.stderr or "", read_text, parse_ok


async def maybe_format_file(
    session: Any | None,
    work_dir: str | Path | None,
    file_path: str | Path,
    old_text: str,
    new_text: str,
    *,
    timeout: float = DEFAULT_FORMAT_TIMEOUT,
) -> FormatOutcome:
    """Format *file_path* after an edit when opted-in (never raises).

    The file on disk must already contain *new_text* (the edit has been
    published).  On success with a change, ``outcome.changed is True`` and
    ``outcome.formatted_text`` holds the new on-disk text.
    """
    try:
        if not is_auto_format_enabled(session, work_dir):
            return FormatOutcome(enabled=False)
        template = resolve_format_command(session, work_dir, file_path)
        if not template:
            return FormatOutcome(enabled=True, applied=False)
        built = build_formatter_argv(work_dir or Path.cwd(), template, file_path)
        if built is None:
            return FormatOutcome(enabled=True, applied=False, error="formatter not installed")
        argv, name = built
        try:
            returncode, stdout, stderr, read_text, parse_ok = await asyncio.to_thread(
                _run_formatter_sync,
                work_dir or Path.cwd(),
                argv,
                str(file_path),
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return FormatOutcome(
                enabled=True,
                applied=False,
                formatter=name,
                error=f"formatter timed out after {timeout:.0f}s",
            )
        if returncode != 0:
            detail = (stderr or stdout or "").strip().splitlines()
            return FormatOutcome(
                enabled=True,
                applied=False,
                formatter=name,
                error=detail[0][:300] if detail else f"formatter exited with code {returncode}",
            )
        if read_text is None:
            return FormatOutcome(
                enabled=True,
                applied=False,
                formatter=name,
                error="formatter output could not be read",
            )
        if not parse_ok:
            # Revert to the pre-format edited text; formatting must never
            # leave the file unparsable.
            try:
                if is_local_kaos():
                    await atomic_write_text_async(
                        Path(str(file_path)),
                        new_text,
                        encoding="utf-8",
                        errors="replace",
                    )
                else:
                    Path(str(file_path)).write_text(new_text, encoding="utf-8", errors="replace")
            except Exception:
                pass
            return FormatOutcome(
                enabled=True,
                applied=False,
                formatter=name,
                error="formatter produced unparsable output; reverted",
            )
        if read_text == new_text:
            return FormatOutcome(enabled=True, applied=True, formatter=name)
        return FormatOutcome(
            enabled=True,
            applied=True,
            changed=True,
            formatted_text=read_text,
            formatter=name,
            note=f"Note: post-edit formatter `{name}` adjusted the file.",
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return FormatOutcome(enabled=True, error=f"{type(exc).__name__}: {exc}")


__all__ = [
    "DEFAULT_FORMAT_TIMEOUT",
    "FormatOutcome",
    "build_formatter_argv",
    "is_auto_format_enabled",
    "maybe_format_file",
    "resolve_format_command",
    "resolve_format_config",
]
