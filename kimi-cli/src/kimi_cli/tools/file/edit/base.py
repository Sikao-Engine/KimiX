"""Shared base class and flow for edit-mode executors."""

from __future__ import annotations

import contextlib
from pathlib import Path
from stat import S_ISREG
from typing import Any

import json_repair

from kaos.path import KaosPath
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.display import DisplayBlock
from kimi_cli.tools.file import FileActions
from kimi_cli.tools.file.check_fmt import (
    check_json_text,
    check_toml_text,
    check_xml_text,
    check_yaml_text,
)
from kimi_cli.tools.file.session_bridge import after_tool
from kimi_cli.tools.file.snapshot_store import record_content_snapshot
from kimi_cli.tools.common import (
    detect_file_encoding_info,
    encode_text_preserving_format,
    looks_like_plausible_text,
)
from kimi_cli.tools.concurrency import record_tool_file_write
from kimi_cli.utils.content_hash import check_expected_version
from kimi_cli.utils.diff import build_diff_blocks
from kimi_cli.utils.io import atomic_write_bytes_async, atomic_write_text_async
from kimi_cli.utils.logging import logger
from kimi_cli.utils.path import (
    is_within_directory,
    is_within_workspace,
    kaos_path_from_tool_input,
    kaos_path_from_user_input,
)
from kimi_cli.vfs import VFS
from kosong.tooling import ToolError, ToolReturnValue

from ..cache_scope import (
    cache_namespace,
    cache_only_write_enabled,
    cache_relative_path,
    cache_scope_note,
    display_cache_path,
    record_cache_written,
    resolve_cache_only_path,
)
from ..fs_cache import invalidate_retrieval_caches_after_write
from ..utils import check_path_protected, is_local_kaos, resolve_vfs


class BaseEditTool:
    """Shared flow for file edit tools: path validation, VFS, approval, format checks."""

    def __init__(self, runtime: Runtime, approval: Approval, session: Session, vfs: VFS | None = None):
        self._work_dir = runtime.builtin_args.KIMI_WORK_DIR
        self._additional_dirs = runtime.additional_dirs
        self._approval = approval
        self._session = session
        self._vfs = vfs
        # Cache-only mode (read-only researcher child sessions): every write is
        # confined to this session's ``.kimix_cache/research/<id>/`` sandbox.
        # Refreshed per call by ``EditFile`` so the flag is never assumed.
        self.cache_only: bool = cache_only_write_enabled(session)
        # Per-path original text format ``(encoding, has_bom, newline)`` captured
        # by ``_read_text`` and restored by ``_write_text`` (non-default formats
        # only; plain UTF-8 without BOM keeps the exact legacy code path).
        self._text_formats: dict[str, tuple[str, bool, str]] = {}

    def _out_prefix(self, is_outside: bool) -> str:
        return "[out of work-dir] " if is_outside else ""

    async def _validate_path(
        self, path: KaosPath, raw_path: str
    ) -> tuple[ToolError | None, bool]:
        """Validate that the path is safe to edit.

        Returns a tuple of (error_or_none, is_inside_workspace).
        """
        resolved_path = path.canonical()
        original_is_absolute = kaos_path_from_user_input(raw_path).is_absolute()

        inside = is_within_workspace(resolved_path, self._work_dir, self._additional_dirs)
        if not inside and not original_is_absolute:
            return (
                ToolError(
                    message=(
                        f"`{raw_path}` is not an absolute path and resolves outside the "
                        "work-dir; pass an absolute path to edit files outside it."
                    ),
                    brief="Invalid path",
                ),
                False,
            )
        protected_paths = self._session.custom_config.get("config_json", {}).get("protected_write_paths")
        if protected_paths and (
            matched := check_path_protected(resolved_path, protected_paths, self._work_dir)
        ):
                return (
                    ToolError(
                        message=f"Editing `{path}` is blocked by protected path rule: `{matched}`.",
                        brief="Protected path",
                    ),
                    False,
                )
        return None, inside

    async def _resolve_for_write(self, path_str: str) -> KaosPath:
        return await resolve_vfs(
            path_str, self._vfs, for_write=True, work_dir=self._work_dir
        )

    def _is_within_workspace(self, path: KaosPath) -> bool:
        return is_within_workspace(path, self._work_dir, self._additional_dirs)

    async def _read_text(self, path: KaosPath) -> str:
        key = str(path)
        formats = getattr(self, "_text_formats", None)
        if formats is None:
            formats = self._text_formats = {}
        raw = await path.read_bytes()
        info = detect_file_encoding_info(raw)
        if info.has_bom and not info.lossy:
            # UTF-8 BOM, UTF-16 LE/BE (BOM), UTF-32 LE/BE (BOM): exact format.
            formats[key] = (info.encoding, True, info.newline)
            return info.text
        if info.encoding in ("utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be") and not info.lossy:
            # BOM-less UTF-16/UTF-32 verified by NUL-parity heuristic.
            formats[key] = (info.encoding, False, info.newline)
            return info.text
        if (
            info.encoding != "utf-8"
            and not info.lossy
            and looks_like_plausible_text(info.text)
        ):
            # Lossless local ANSI (e.g. cp936/GBK) or verified fallback codec.
            formats[key] = (info.encoding, False, info.newline)
            return info.text
        # Plain UTF-8 keeps its prevailing line-ending style (LF or CRLF) on write.
        if info.encoding == "utf-8" and not info.lossy:
            formats[key] = ("utf-8", False, info.newline)
        else:
            formats.pop(key, None)
        return await path.read_text(errors="replace")

    async def _write_text(
        self, path: KaosPath, content: str, *, connect: bool = True
    ) -> str | None:
        """Atomically publish *content* (local paths), then run ``after_tool``.

        Remote Kaos backends keep their own ``write_text``/``write_bytes``.
        Non-UTF-8 / BOM formats recorded by ``_read_text`` are preserved;
        unencodable characters fail before touching the file.  The returned
        post-write bridge info (or ``None``) is merged into the edit result by
        the mode executor that called this method.
        """
        key = str(path)
        formats = getattr(self, "_text_formats", None)
        fmt = formats.get(key) if formats is not None else None
        with contextlib.suppress(Exception):
            from kimi_cli.soul.fs_checkpoint import record_pre_edit_for_session

            record_pre_edit_for_session(self._session, str(path))

        if fmt is None:
            if is_local_kaos():
                await atomic_write_text_async(
                    Path(str(path)), content, encoding="utf-8", errors="replace"
                )
            else:
                await path.write_text(content, errors="replace")
        else:
            enc, has_bom, newline = fmt
            try:
                payload = encode_text_preserving_format(
                    content, enc, has_bom, newline
                )
            except UnicodeEncodeError as exc:
                raise ValueError(
                    f"Cannot write edited content in original file encoding "
                    f"'{enc}': some characters (e.g. {content[exc.start:exc.end]!r}) "
                    f"cannot be represented in {enc}. Convert the file to UTF-8 "
                    f"first or adjust the replacement text. ({exc})"
                ) from exc
            if not has_bom and is_local_kaos():
                # Keep atomic_write_text_async (and its monkeypatch hooks) for
                # BOM-less non-UTF-8 files (e.g. cp936) while writing exact bytes.
                normalized_text = payload.decode(enc)
                await atomic_write_text_async(
                    Path(str(path)), normalized_text, encoding=enc, errors="strict"
                )
            elif is_local_kaos():
                await atomic_write_bytes_async(Path(str(path)), payload)
            else:
                await path.write_bytes(payload)
        # Post-write retrieval hooks (read cache, incremental repo-map
        # refresh of ONLY this file, edit telemetry). Failure-isolated.
        try:
            await invalidate_retrieval_caches_after_write(
                self._work_dir, self._session, str(path)
            )
        except Exception:
            pass
        if not connect:
            return None
        try:
            work_dir = getattr(self, "_work_dir", None)
            return await after_tool(
                "edit",
                "edit",
                path=str(path),
                paths=None,
                cwd=str(work_dir) if work_dir is not None else None,
            )
        except Exception:
            return None

    async def _remove_file(self, path: KaosPath) -> None:
        Path(str(path)).unlink()

    async def _ensure_parent(self, path: KaosPath) -> None:
        parent = Path(str(path)).parent
        if parent and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)

    async def _check_format(self, file_path_str: str, content: str) -> tuple[str | None, bool]:
        """Return (format_error_message, is_json) for *content*."""
        suffix = Path(file_path_str).suffix.lower()
        is_json = suffix == ".json"
        fmt_error: str | None = None
        if is_json:
            fmt_error = check_json_text(content)
        elif suffix in (".yaml", ".yml"):
            fmt_error = check_yaml_text(content)
        elif suffix == ".toml":
            fmt_error = check_toml_text(content)
        elif suffix == ".xml":
            fmt_error = check_xml_text(content)
        return fmt_error, is_json

    async def _try_repair_json(self, content: str) -> str | None:
        try:
            repaired = json_repair.repair_json(content, return_objects=False)
            if repaired:
                return repaired
        except Exception:
            logger.debug("json repair failed")
        return None

    async def _request_approval(
        self,
        name: str,
        action: FileActions,
        display_path: str,
        justification: str | None,
        original_content: str,
        new_content: str,
    ) -> ToolReturnValue | None:
        """Request approval and return a ToolReturnValue on rejection, or None if approved."""
        diff_blocks: list[DisplayBlock] = await build_diff_blocks(
            display_path, original_content, new_content
        )
        prompt_text = f"Edit file `{display_path}`"
        if justification:
            prompt_text += f" — {justification}"
        return await self.approve_write(name, action, prompt_text, diff_blocks)

    async def approve_write(
        self,
        name: str,
        action: FileActions,
        description: str,
        display: list[DisplayBlock] | None = None,
    ) -> ToolReturnValue | None:
        """Ask for approval unless the write is cache-only (then auto-approve).

        A read-only researcher child has no user attached to its turn, so
        requesting approval would block forever; its writes are confined to the
        session's own ``.kimix_cache/`` sandbox, so they are pre-approved.
        """
        if self.cache_only:
            return None
        result = await self._approval.request(name, action, description, display=display)
        if not result:
            return result.rejection_error()
        return None

    def resolve_tool_path(
        self, raw_path: str
    ) -> tuple[KaosPath | None, str | None, str | None]:
        """Resolve *raw_path*, honoring the cache-only write scope.

        Returns ``(path, cache_relative_path, error_message)``.  In a normal
        session the path is the usual work-dir-relative resolution and the
        relative path is ``None``; in cache-only mode the path is forced inside
        this session's ``<work dir>/.kimix_cache/research/<id>/`` sandbox and
        the relative path is the ``.kimix_cache``-relative spelling to show the
        model.
        """
        if not self.cache_only:
            return kaos_path_from_tool_input(raw_path, self._work_dir), None, None
        resolved, error = resolve_cache_only_path(
            raw_path, self._work_dir, cache_namespace(self._session)
        )
        if error is not None or resolved is None:
            return None, None, error or "Invalid cache path."
        rel = cache_relative_path(resolved, self._work_dir)
        if rel is None:  # pragma: no cover - resolve_cache_only_path guarantees it
            return None, None, "Path is outside the cache sandbox."
        return resolved, rel, None

    def display_for(self, path: KaosPath, rel_path: str | None) -> str:
        """Display spelling of *path* (cache-relative in sandbox mode)."""
        if rel_path:
            return display_cache_path(rel_path)
        return str(path).replace("\\", "/")

    def record_cache_write(self, rel_path: str | None) -> None:
        """Record a successful cache-only write; no-op for normal sessions."""
        if self.cache_only:
            record_cache_written(self._session, rel_path)

    def cache_note(self, rel_path: str | None) -> str:
        """Sandbox note appended to a successful cache-only edit message."""
        if not self.cache_only:
            return ""
        return cache_scope_note(rel_path)

    async def _check_conflicts(
        self,
        display_path: str,
        content: str,
        *,
        allow_conflicts: bool = False,
    ) -> ToolError | None:
        """Pre-apply guard: refuse files containing conflict markers."""
        if allow_conflicts:
            return None
        from kimi_cli.tools.file.conflict_detect import scan_conflict_lines

        blocks = scan_conflict_lines(content.replace("\r\n", "\n").splitlines())
        if blocks:
            lines_str = "\n".join(
                f"  line {b.start_line}-{b.end_line}: <<<<<<< ... ======= ... >>>>>>>"
                for b in blocks
            )
            return ToolError(
                message=(
                    f"Conflict markers detected in `{display_path}`; refusing to edit.\n{lines_str}\n"
                    "Resolve the conflict or pass allow_conflicts=true."
                ),
                brief="Conflict markers detected",
            )
        return None

    def _check_staleness(self, display_path: str, p: KaosPath) -> ToolError | None:
        """Staleness guard before writing."""
        if not self._session.file_mtime.mark_dirty(str(p)):
            return ToolError(
                message=(
                    f"`{display_path}` changed externally or was written after the last read. "
                    "Re-read it, then re-issue the edit."
                ),
                brief="Stale file",
            )
        return None

    # ------------------------------------------------------------------
    # Editing safeguards
    # ------------------------------------------------------------------

    def idempotent_replay(self, params: Any) -> ToolReturnValue | None:
        """Return an idempotent ToolOk when ``params.patch_id`` already committed."""
        try:
            patch_id = getattr(params, "patch_id", None)
            if not patch_id:
                return None
            from ..scope_guard import idempotent_patch_result

            return idempotent_patch_result(self._session, patch_id)
        except Exception:
            return None

    def expected_version_error(
        self, display_path: str, text: str, params: Any
    ) -> ToolError | None:
        """Reject a stale edit before any mutation when expected hashes mismatch."""
        expected_hash = getattr(params, "expected_hash", None)
        expected_sha256 = getattr(params, "expected_sha256", None)
        if not expected_hash and not expected_sha256:
            return None
        detail = check_expected_version(
            text,
            expected_hash=expected_hash,
            expected_sha256=expected_sha256,
        )
        if detail is None:
            return None
        return ToolError(
            message=(
                f"Stale version for `{display_path}`: {detail} "
                "Re-read the file and retry with the new hash."
            ),
            brief="Stale version",
        )

    async def apply_post_edit_formatter(
        self, path: KaosPath, old_text: str, new_text: str
    ) -> tuple[str, str | None]:
        """Run the opt-in post-edit formatter; returns ``(effective_text, note)``."""
        try:
            from ..formatter import maybe_format_file

            outcome = await maybe_format_file(
                self._session, self._work_dir, path, old_text, new_text
            )
            if outcome.changed and outcome.formatted_text is not None:
                with contextlib.suppress(Exception):
                    record_content_snapshot(
                        self._session, str(path), outcome.formatted_text, seen_lines=None
                    )
                with contextlib.suppress(Exception):
                    record_tool_file_write(path, outcome.formatted_text)
                return outcome.formatted_text, outcome.note
            return new_text, outcome.note if outcome.changed else None
        except Exception:
            return new_text, None

    def record_commit(
        self,
        p: KaosPath,
        display_path: str,
        old_text: str,
        new_text: str,
        params: Any,
        *,
        tool: str = "edit",
    ) -> list[str]:
        """Record edit artifact / patch-id commit / scope warning (isolated)."""
        warnings: list[str] = []
        try:
            from ..scope_guard import (
                check_scope_allowlist,
                record_committed_patch,
                record_edit_artifact,
                record_out_of_scope_edit,
            )
        except Exception:
            return warnings
        try:
            record_edit_artifact(
                self._session,
                path=display_path,
                before_text=old_text,
                after_text=new_text,
                patch_id=getattr(params, "patch_id", None),
                tool=tool,
            )
        except Exception:
            pass
        try:
            record_committed_patch(
                self._session,
                getattr(params, "patch_id", None),
                tool=tool,
                path=display_path,
            )
        except Exception:
            pass
        try:
            if not self.cache_only:
                warning = check_scope_allowlist(
                    self._work_dir,
                    self._session,
                    p,
                    display_path=display_path,
                )
                if warning:
                    warnings.append(warning)
                    record_out_of_scope_edit(self._session, display_path, warning)
        except Exception:
            pass
        return warnings

    async def _stat_is_regular_file(self, path: KaosPath) -> tuple[bool, bool]:
        """Return (exists_and_is_regular_file, is_directory_or_other)."""
        try:
            st = await path.stat()
            return S_ISREG(st.st_mode), not S_ISREG(st.st_mode)
        except FileNotFoundError:
            return False, False

    def _wrap_exception(
        self, params: Any, display_path: str, exc: Exception
    ) -> ToolError:
        logger.warning("edit failed: {path}: {error}", path=params.file_path, error=exc)
        _outside = False
        with contextlib.suppress(Exception):
            _outside = not is_within_directory(
                kaos_path_from_tool_input(params.file_path or display_path, self._work_dir).canonical(),
                self._work_dir,
            )
        return ToolError(
            message=f"{self._out_prefix(_outside)}Failed to edit {display_path}. Error: {exc}",
            brief="Failed to edit file",
        )
