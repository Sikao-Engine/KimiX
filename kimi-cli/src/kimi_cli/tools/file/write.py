import contextlib
from pathlib import Path
from typing import Literal, override

import json_repair
from pydantic import AliasChoices, BaseModel, Field, field_validator
from pydantic.json_schema import SkipJsonSchema

from kaos.path import KaosPath
from kimi_cli import logger
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.common import (
    detect_file_encoding_info,
    encode_text_preserving_format,
    looks_like_plausible_text,
)
from kimi_cli.tools.concurrency import file_lock_keys, record_tool_file_write
from kimi_cli.tools.display import DiffDisplayBlock
from kimi_cli.tools.file import FileActions
from kimi_cli.tools.file.check_fmt import (
    check_json_text,
    check_toml_text,
    check_xml_text,
    check_yaml_text,
)
from kimi_cli.tools.file.edit_safety import create_edit_parse_guard
from kimi_cli.tools.file.session_bridge import after_tool, before_tool, merge_message
from kimi_cli.utils.content_hash import check_expected_version
from kimi_cli.utils.diff import build_diff_blocks, format_unified_diff
from kimi_cli.utils.io import atomic_write_text_async
from kimi_cli.utils.path import (
    is_within_directory,
    is_within_workspace,
    kaos_path_from_tool_input,
    kaos_path_from_user_input,
)
from kimi_cli.utils.keyed_lock import keyed_locks
from kimi_cli.vfs import VFS
from kosong.tooling import CallableTool2, DisplayBlock, ToolError, ToolOk, ToolReturnValue, alias_note

from .auto_generated import (
    assert_editable_file,
    detect_auto_generated_marker,
    is_auto_generated_file_name,
)
from .cache_scope import (
    cache_namespace,
    cache_only_write_enabled,
    cache_relative_path,
    cache_scope_note,
    display_cache_path,
    record_cache_written,
    resolve_cache_only_path,
)
from .conflict_detect import (
    ConflictError,
    conflict_region_present,
    conflict_regions_equal,
    expand_content_tokens,
    find_dangling_openers,
    get_conflict_history,
    parse_bulk_directives,
    parse_conflict_uri,
    scan_conflict_lines,
    splice_conflict,
)
from .fs_cache import (
    invalidate_fs_scan_after_write,
    invalidate_retrieval_caches_after_write,
)
from .scope_guard import (
    check_scope_allowlist,
    check_whole_file_rewrite,
    idempotent_patch_result,
    record_committed_patch,
    record_edit_artifact,
    record_out_of_scope_edit,
    record_whole_file_rewrite,
)
from .snapshot_store import record_content_snapshot
from .utils import is_local_kaos, resolve_vfs, workspace_rel_path

_BASE_DESCRIPTION = (
    "Writes a file to the local filesystem, overwriting if one exists.\n\n"
    "Missing parent directories are created automatically.\n\n"
    "Use this tool to create new files or overwrite existing files. "
    "For partial changes, use the edit tool instead."
)


async def _atomic_write_kaos_text(
    p: KaosPath,
    text: str,
    *,
    errors: str = "strict",
    encoding: str = "utf-8",
    has_bom: bool = False,
    newline: str | None = None,
) -> bytes:
    """Publish *text* atomically in the target format and return the bytes written.

    On the local filesystem the write is a temp sibling + ``os.replace`` (native
    accelerated when available), so a crash or failed replace never truncates
    the target. Non-local Kaos backends (e.g. SSH) keep their own async write.
    Encoding is validated strictly *before* touching the target file.
    """
    if encoding == "utf-8" and not has_bom and newline is None:
        payload = text.encode("utf-8", errors)
        if is_local_kaos():
            await atomic_write_text_async(
                Path(str(p)), text, encoding="utf-8", errors=errors
            )
        else:
            await p.write_text(text, encoding="utf-8", errors=errors)
        return payload

    payload = encode_text_preserving_format(text, encoding, has_bom, newline)
    # Re-decoding payload with the BOM-less codec yields the exact string
    # (including a leading U+FEFF when has_bom=True) that re-encodes to `payload`.
    # Using atomic_write_text_async keeps the shared atomic publish helper and
    # its failure-injection seams working for every encoding.
    text_for_write = payload.decode(encoding)
    if is_local_kaos():
        await atomic_write_text_async(
            Path(str(p)), text_for_write, encoding=encoding, errors="strict"
        )
    else:
        await p.write_text(text_for_write, encoding=encoding, errors="strict")
    return payload

# Fuzzy mode map — maps common synonyms to canonical values
_MODE_MAP: dict[str, Literal["overwrite", "append"]] = {
    # overwrite synonyms
    "overwrite": "overwrite",
    "over_write": "overwrite",
    "over-write": "overwrite",
    "replace": "overwrite",
    "write": "overwrite",
    "create": "overwrite",
    "new": "overwrite",
    "truncate": "overwrite",
    "rewrite": "overwrite",
    "set": "overwrite",
    "put": "overwrite",
    # append synonyms
    "append": "append",
    "add": "append",
    "concat": "append",
    "concatenate": "append",
    "extend": "append",
    "attach": "append",
    "insert": "append",
    "prepend": "append",
    "after": "append",
}


class Params(BaseModel):
    model_config = {"populate_by_name": True}

    file_path: str = Field(
        validation_alias=AliasChoices("file_path", "path"),
        description="Path to the file to write (alias: path).",
    )
    content: str = Field(
        validation_alias=AliasChoices("content", "text"),
        description="Content to write to the file.",
    )
    justification: SkipJsonSchema[str | None] = None
    mode: SkipJsonSchema[Literal["overwrite", "append"]] = "overwrite"
    auto_fix_json: SkipJsonSchema[bool] = Field(
        default=False,
        description="Repair broken JSON.",
    )
    mkdir: SkipJsonSchema[bool] = Field(
        default=True,
        description="Create parent dirs.",
    )
    show_diff: SkipJsonSchema[bool] = Field(
        default=False,
        description="Include unified diff.",
    )
    allow_conflicts: SkipJsonSchema[bool] = Field(
        default=False,
        description=(
            "Allow conflict markers."
        ),
    )
    allow_auto_generated: SkipJsonSchema[bool] = Field(
        default=False,
        description=(
            "Allow auto-generated files."
        ),
    )
    expected_hash: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "Optional xxh64 hash."
        ),
    )
    expected_sha256: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "Optional sha256 hash."
        ),
    )
    patch_id: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "Idempotency key."
        ),
    )
    connect: SkipJsonSchema[bool] = Field(
        default=True,
        description=(
            "Query session server."
        ),
    )

    @field_validator("mode", mode="before")
    @classmethod
    def _validate_mode(cls, v: str) -> str:
        normalized = v.strip().lower().replace("-", "_")
        canonical = _MODE_MAP.get(normalized)
        if canonical is None:
            raise ValueError(
                f"Invalid mode '{v}'. Use 'overwrite' or 'append' (or a known synonym)."
            )
        return canonical


class WriteFile(CallableTool2[Params]):
    name: str = "write"
    description: str = _BASE_DESCRIPTION
    params: type[Params] = Params

    def __init__(self, runtime: Runtime, approval: Approval, session: Session, vfs: VFS | None = None):
        self.description = _BASE_DESCRIPTION
        super().__init__(description=self.description)
        self._work_dir = runtime.builtin_args.KIMI_WORK_DIR
        self._additional_dirs = runtime.additional_dirs
        self._approval = approval
        self._session = session
        self._vfs = vfs
    async def _validate_path(
        self, path: KaosPath, raw_path: str
    ) -> tuple[ToolError | None, bool]:
        """Validate that the path is safe to write.

        Returns:
            A tuple of (error_or_none, is_inside_workspace).
        """
        resolved_path = path.canonical()
        original_is_absolute = kaos_path_from_user_input(raw_path).is_absolute()

        inside = is_within_workspace(
            resolved_path, self._work_dir, self._additional_dirs
        )
        if not inside and not original_is_absolute:
            return (
                ToolError(
                    message=(
                        f"`{raw_path}` is not an absolute path; a file outside "
                        "the working directory needs an absolute path."
                    ),
                    brief="Invalid path",
                ),
                False,
            )

        protected_paths = self._session.custom_config.get("config_json", {}).get("protected_write_paths")
        if protected_paths:
            from .utils import check_path_protected
            if matched := check_path_protected(resolved_path, protected_paths, self._work_dir):
                return (
                    ToolError(
                        message=f"Writing to `{path}` is blocked by protected path rule: `{matched}`.",
                        brief="Protected path",
                    ),
                    False,
                )

        return None, inside

    @override
    async def __call__(self, params: Params) -> ToolReturnValue:
        server_info: str | None = None
        if getattr(params, "connect", False):
            try:
                work_dir = getattr(self, "_work_dir", None)
                server_info = await before_tool(
                    "write",
                    "write",
                    path=params.file_path,
                    paths=None,
                    cwd=str(work_dir) if work_dir is not None else None,
                )
            except Exception:
                server_info = None
        ret = await self._call_core(params)
        if server_info:
            ret = ret.model_copy(update={"message": merge_message(ret.message, server_info)})
        return ret

    async def _after_write_info(self, p: KaosPath, *, connect: bool = True) -> str | None:
        """Post-write ``after_tool`` bridge query (never raises)."""
        if not connect:
            return None
        try:
            work_dir = getattr(self, "_work_dir", None)
            return await after_tool(
                "write",
                "write",
                path=str(p),
                paths=None,
                cwd=str(work_dir) if work_dir is not None else None,
            )
        except Exception:
            return None

    async def _call_core(self, params: Params) -> ToolReturnValue:
        # The former `TODO: checks:` block here asked for a "path may contain secrets"
        # warning.  That check is deliberately NOT implemented in the write path: refusing or
        # annotating writes by filename heuristics would change tool-visible behaviour and
        # belongs to the secret-redaction subsystem, which already provides
        # `kimi_cli/utils/export.py::_looks_like_secret_filename` and the `soul/slash.py`
        # export warning.  Tracked as finding F-31 in reviews/tools/90-findings.md; the TODO
        # is removed so it cannot silently rot (FP-01).
        if not params.file_path:
            return ToolError(
                message="File path cannot be empty.",
                brief="Empty file path",
            )
        replay = idempotent_patch_result(self._session, params.patch_id)
        if replay is not None:
            return replay

        # Cache-scoped mode (read-only researcher child sessions): the caller may
        # only name a *relative* file, which is resolved inside this session's
        # ``<work dir>/.kimix_cache/research/<id>/`` sandbox.  Rewriting the
        # argument to that absolute path keeps the rest of the flow (VFS,
        # snapshots, size verification) identical and makes every later
        # `[out of work-dir]` check pass.
        cache_only = cache_only_write_enabled(self._session)
        cache_rel: str | None = None
        if cache_only:
            resolved, cache_error = resolve_cache_only_path(
                params.file_path,
                self._work_dir,
                cache_namespace(self._session),
            )
            if cache_error is not None or resolved is None:
                return ToolError(
                    message=cache_error or "Invalid cache path.",
                    brief="Invalid cache path",
                )
            cache_rel = cache_relative_path(resolved, self._work_dir)
            if cache_rel is None:
                # Defensive: resolve_cache_only_path already guarantees this.
                return ToolError(
                    message="Resolved path is outside the cache sandbox.",
                    brief="Invalid cache path",
                )
            params = params.model_copy(update={"file_path": str(resolved)})
        display_path = (
            display_cache_path(cache_rel)
            if cache_rel
            else params.file_path.replace("\\", "/")
        )
        # Plan 24: conflict:// URIs resolve recorded marker blocks instead of
        # writing a path — dispatch before any KaosPath resolution.
        if "conflict://" in params.file_path:
            return await self._dispatch_conflict_write(params)

        try:
            p = kaos_path_from_tool_input(params.file_path, self._work_dir)
            logical_path = p
            display_logical_path = str(logical_path).replace("\\", "/")
            # A cache-only path is inside its sandbox by construction.  The
            # sandbox's physical path can differ from a short/symlinked work-dir
            # spelling, so the usual prefix test would wrongly say "out of work-dir".
            _outside = False if cache_only else not is_within_directory(
                logical_path.canonical(), self._work_dir
            )
            err, path_is_inside = await self._validate_path(logical_path, params.file_path)
            if err:
                err.message = f"[out of work-dir] {err.message}" if _outside else err.message
                return err

            p = await resolve_vfs(params.file_path, self._vfs, for_write=True, work_dir=self._work_dir)
            display_p = str(p).replace("\\", "/")
            # Serialize the whole read-modify-write on the canonical target
            # path.  The path lock is held across directory creation, target
            # reads, approval, the atomic write, post-write verification and
            # the parse guard's automatic repair so concurrent calls cannot
            # lose updates, observe torn files, or race the size check.
            keys = file_lock_keys(logical_path, p)
            async with keyed_locks(keys):
                return await self._apply_write(
                    params=params,
                    p=p,
                    logical_path=logical_path,
                    display_path=display_path,
                    display_logical_path=display_logical_path,
                    display_p=display_p,
                    cache_only=cache_only,
                    cache_rel=cache_rel,
                    _outside=_outside,
                    path_is_inside=path_is_inside,
                )

        except Exception as e:
            logger.warning(
                "write failed: {path}: {error}", path=params.file_path, error=e
            )
            _outside_ex = False
            if not cache_only:
                with contextlib.suppress(Exception):
                    _outside_ex = not is_within_directory(
                        kaos_path_from_tool_input(params.file_path, self._work_dir).canonical(),
                        self._work_dir,
                    )
            return ToolError(
                message=f"{'[out of work-dir] ' if _outside_ex else ''}Failed to write to {display_path}: {e}.",
                brief="Failed to write file",
            )

    async def _apply_write(
        self,
        *,
        params: Params,
        p: KaosPath,
        logical_path: KaosPath,
        display_path: str,
        display_logical_path: str,
        display_p: str,
        cache_only: bool,
        cache_rel: str | None,
        _outside: bool,
        path_is_inside: bool,
    ) -> ToolReturnValue:
        rel_path = (
            display_cache_path(cache_rel)
            if (cache_only and cache_rel)
            else workspace_rel_path(logical_path, self._work_dir)
        )
        if await p.is_dir():
            return ToolError(
                message=f"Path is a directory, not a file: {rel_path}",
                brief="Path is a directory",
            )

        # Create parent directories (or fail if mkdir=False)
        parent = p.parent
        if not await parent.exists():
            if params.mkdir:
                try:
                    await parent.mkdir(parents=True, exist_ok=True)
                except OSError as e:
                    return ToolError(
                        message=f"{'[out of work-dir] ' if _outside else ''}Failed to create parent directory for {display_p}: {e}",
                        brief="Parent directory not found",
                    )
            else:
                return ToolError(
                    message=f"{'[out of work-dir] ' if _outside else ''}Parent directory does not exist: {parent}. Set mkdir=True to create it.",
                    brief="Directory not found",
                )

        old_text = ""
        file_existed = False
        out_encoding = "utf-8"
        out_has_bom = False
        out_newline: str | None = None
        try:
            old_raw = await p.read_bytes()
            file_existed = True
        except FileNotFoundError:
            old_raw = b""
        if file_existed:
            info = detect_file_encoding_info(old_raw)
            old_text = info.text.replace("\r\n", "\n").replace("\r", "\n")
            is_utf16_or_32 = info.encoding in (
                "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be"
            )
            has_nul_binary = (not is_utf16_or_32) and b"\x00" in old_raw[:8192]
            if (
                not info.lossy
                and not has_nul_binary
                and looks_like_plausible_text(info.text)
            ):
                out_encoding = info.encoding
                out_has_bom = info.has_bom
                if info.encoding == "utf-8" and not info.has_bom:
                    out_newline = None if params.mode == "overwrite" else info.newline
                else:
                    out_newline = (
                        info.newline
                        if info.newline in ("\r\n", "\n", "\r")
                        else None
                    )
        # Expected-version guard — reject a stale write before
        # any snapshot/approval/mutation when the expected hash mismatches.
        if params.expected_hash or params.expected_sha256:
            detail = check_expected_version(
                old_text if file_existed else "",
                expected_hash=params.expected_hash,
                expected_sha256=params.expected_sha256,
            )
            if detail is not None:
                return ToolError(
                    message=(
                        f"{'[out of work-dir] ' if _outside else ''}Stale version for "
                        f"`{display_path}`: {detail} Re-read the file and retry with the new hash."
                    ),
                    brief="Stale version",
                )
        # Plan 25: auto-generated guard — refuse to modify files that
        # appear machine-generated (overwrite AND append) unless opted out.
        # Refusal happens before approval (no diff shown for refused writes).
        if file_existed and not params.allow_auto_generated:
            gen_err = await assert_editable_file(
                str(p), display_path=rel_path, session=self._session
            )
            if gen_err:
                marker = (
                    Path(str(p)).name
                    if is_auto_generated_file_name(str(p))
                    else (detect_auto_generated_marker(old_text, str(p)) or "generated")
                )
                return ToolError(
                    message=(
                        f'Refused to write auto-generated file {rel_path} (marker: "{marker}"). '
                        "Edit its source/template and regenerate, or pass "
                        "allow_auto_generated=true to override."
                    ),
                    brief="Auto-generated file",
                )
        # Plan 25: pre-overwrite safety snapshot — a mistaken overwrite
        # stays recoverable within the session via the snapshot store.
        if params.mode == "overwrite" and file_existed:
            with contextlib.suppress(Exception):
                record_content_snapshot(
                    self._session, str(p), old_text, seen_lines=None
                )

        new_text = params.content if params.mode == "overwrite" else old_text + params.content
        if out_encoding != "utf-8" or out_has_bom or out_newline is not None:
            try:
                encode_text_preserving_format(
                    new_text, out_encoding, out_has_bom, out_newline
                )
            except UnicodeEncodeError as exc:
                bad_chars = new_text[exc.start : exc.end]
                return ToolError(
                    message=(
                        f"Cannot write `{display_p}` in original file encoding "
                        f"`{out_encoding}` without data loss: character(s) "
                        f"{bad_chars!r} cannot be represented in {out_encoding}. "
                        f"Convert the file to UTF-8 first, or remove/replace the "
                        f"unsupported character(s). ({exc})"
                    ),
                    brief="Encoding error",
                )

        # In-memory format validation & fix (before any write)
        fmt_error = None
        file_path_str = str(logical_path)
        is_json = file_path_str.lower().endswith(".json")
        if is_json:
            fmt_error = check_json_text(new_text)
        elif file_path_str.lower().endswith((".yaml", ".yml")):
            fmt_error = check_yaml_text(new_text)
        elif file_path_str.lower().endswith(".toml"):
            fmt_error = check_toml_text(new_text)
        elif file_path_str.lower().endswith(".xml"):
            fmt_error = check_xml_text(new_text)

        # Try to repair broken JSON before building diff (if auto_fix_json is enabled)
        _repair_diff: str | None = None
        if is_json and fmt_error and params.auto_fix_json:
            try:
                repaired_text = json_repair.repair_json(new_text, return_objects=False)
                if repaired_text and repaired_text != new_text:
                    _repair_diff = format_unified_diff(
                        new_text, repaired_text, file_path_str
                    )
                    new_text = repaired_text
                    fmt_error = None
            except Exception:
                pass
            # else: auto_fix_json=False — leave fmt_error as-is, error reported below

        # Minimal-diff rewrite warning + editable-allowlist scope
        # warning (computed before approval so the note is part of the result).
        rewrite_warning: str | None = None
        rewrite_assessment = None
        if params.mode == "overwrite" and file_existed:
            try:
                rewrite_warning, rewrite_assessment = check_whole_file_rewrite(
                    old_text, new_text, display_path=display_path
                )
            except Exception:
                rewrite_warning = None
                rewrite_assessment = None
        scope_warning: str | None = None
        if not cache_only:
            try:
                scope_warning = check_scope_allowlist(
                    self._work_dir, self._session, p, display_path=display_path
                )
            except Exception:
                scope_warning = None

        # Build diff blocks
        diff_blocks: list[DisplayBlock]
        if params.mode == "append" and file_existed:
            # Fast path: synthetic diff for append
            old_lines = old_text.splitlines()
            old_start = max(1, len(old_lines) - 2)
            old_context = "\n".join(old_lines[old_start - 1 :]) if old_lines else ""
            new_context = (
                (old_context + "\n" if old_context else "") + params.content
            ).rstrip("\n")
            diff_blocks = [
                DiffDisplayBlock(
                    path=file_path_str,
                    old_text=old_context,
                    new_text=new_context,
                    old_start=old_start,
                    new_start=old_start,
                )
            ]
        else:
            diff_blocks = await build_diff_blocks(
                file_path_str,
                old_text,
                new_text,
            )

        action = (
            FileActions.EDIT
            if path_is_inside
            else FileActions.EDIT_OUTSIDE
        )

        # Request approval
        approval_text = f"Write file `{display_logical_path}`"
        if params.justification:
            approval_text += f" — {params.justification}"
        if not cache_only:
            # Cache-only writes are confined to the session's own scratch
            # sandbox and the researcher child has no user to ask, so the
            # request is skipped instead of hanging on an unanswerable prompt.
            result = await self._approval.request(
                self.name,
                action,
                approval_text,
                display=diff_blocks,
            )
            if not result:
                return result.rejection_error()

        # Write content to file (plan 24: mode-aware conflict guard).
        conflict_err, conflict_note, old_had_blocks = await self._conflict_guard(
            display_p,
            old_text,
            params.content,
            params.mode,
            file_existed=file_existed,
            allow_conflicts=params.allow_conflicts,
        )
        if conflict_err:
            return conflict_err
        # Plan 25: establish the FileMTime write baseline. mark_dirty
        # returns False when the file changed externally since the last
        # read (or was already written since) — the write proceeds
        # (it already passed approval) but the result gains a drift note
        # and the snapshot keeps the drift recoverable.
        _drift_note: str | None = None
        try:
            if not self._session.file_mtime.mark_dirty(params.file_path):
                _drift_note = (
                    "Note: file changed since last read; snapshot recorded."
                )
        except Exception:
            pass
        # Append is realized as a full-file atomic rewrite under the path
        # lock: OS append mode would let readers observe a half-appended tail
        # and made size verification racy against concurrent writers.
        with contextlib.suppress(Exception):
            from kimi_cli.soul.fs_checkpoint import record_pre_edit_for_session

            record_pre_edit_for_session(self._session, str(p))
        written_payload = await _atomic_write_kaos_text(
            p,
            new_text,
            errors="strict",
            encoding=out_encoding,
            has_bom=out_has_bom,
            newline=out_newline,
        )
        text_at_write = new_text
        # Opt-in deterministic post-edit formatter (disabled by
        # default). Failure-isolated; when it changed the file, bookkeeping and
        # size verification use the formatted text.
        fmt_note: str | None = None
        try:
            from .formatter import maybe_format_file

            fmt_outcome = await maybe_format_file(
                self._session, self._work_dir, p, old_text, new_text
            )
            if fmt_outcome.changed and fmt_outcome.formatted_text is not None:
                new_text = fmt_outcome.formatted_text
                with contextlib.suppress(Exception):
                    record_content_snapshot(
                        self._session, str(p), new_text, seen_lines=None
                    )
            if fmt_outcome.note:
                fmt_note = fmt_outcome.note
        except Exception:
            fmt_note = None
        record_tool_file_write(p, new_text)
        post_write_info = await self._after_write_info(
            p, connect=getattr(params, "connect", True)
        )
        expected_size = len(written_payload)
        if new_text != text_at_write:
            with contextlib.suppress(Exception):
                expected_size = len(
                    encode_text_preserving_format(
                        new_text, out_encoding, out_has_bom, out_newline
                    )
                )

        # Post-write size verification
        try:
            actual_size = (await p.stat()).st_size
        except Exception as e:
            logger.warning(
                "write verification failed: {path}: {error}", path=params.file_path, error=e
            )
            return ToolError(
                message=(
                    f"{'[out of work-dir] ' if _outside else ''}Write verification failed "
                    f"for {display_p}: {e}."
                ),
                brief="Verification failed",
            )
        if actual_size != expected_size:
            return ToolError(
                message=(
                    f"{'[out of work-dir] ' if _outside else ''}Write verification failed "
                    "(size mismatch): "
                    f"expected {expected_size} bytes, got {actual_size} bytes. "
                    f"Path: {display_path}"
                ),
                brief="Verification failed",
            )

        # Compute file size in-memory
        file_size = expected_size
        # Plan 25: post-write snapshot (empty seen-lines: authoring
        # content is not knowing line numbers) + FS-cache invalidation.
        with contextlib.suppress(Exception):
            record_content_snapshot(
                self._session, str(p), new_text, seen_lines=None
            )
        with contextlib.suppress(Exception):
            invalidate_fs_scan_after_write(str(p))
        with contextlib.suppress(Exception):
            await invalidate_retrieval_caches_after_write(self._work_dir, self._session, str(p))
        action_desc = "overwritten" if params.mode == "overwrite" else "appended to"
        # Reusable edit artifact + patch-id commit + telemetry.
        with contextlib.suppress(Exception):
            record_edit_artifact(
                self._session,
                path=display_path,
                before_text=old_text,
                after_text=new_text,
                patch_id=params.patch_id,
                tool="write",
            )
        with contextlib.suppress(Exception):
            record_committed_patch(
                self._session,
                params.patch_id,
                tool="write",
                path=display_path,
                message=f"{action_desc}: {display_path}",
            )
        with contextlib.suppress(Exception):
            if rewrite_warning and rewrite_assessment is not None:
                record_whole_file_rewrite(
                    self._session, display_path, rewrite_assessment
                )
            if scope_warning:
                record_out_of_scope_edit(self._session, display_path, scope_warning)

        guard = create_edit_parse_guard(
            self._session,
            variant="write",
            arg=params.model_dump(),
            enabled_for_write=True,
        )
        if not file_existed:
            guard.mark_created(str(logical_path))
        await guard.observe_applied(str(logical_path), old_text, new_text)
        notes = await guard.finish(
            revert_on_failure=not getattr(params, "allow_conflicts", False)
        )
        if guard.reverted:
            # The parse guard rolled the write back (or removed a new file that
            # would not parse): report a failure instead of success.
            with contextlib.suppress(Exception):
                record_tool_file_write(p, old_text)
                record_content_snapshot(
                    self._session, str(p), old_text, seen_lines=None
                )
            if file_existed:
                msg = (
                    f"Write not applied to {rel_path}: content would not parse; "
                    "the file was left unchanged (restored previous content)."
                )
            else:
                msg = (
                    f"Write not applied to {rel_path}: content would not parse; "
                    "the file was left unchanged (not created)."
                )
            summary_lines = "\n".join(notes).splitlines()[:20]
            summary = "\n".join(summary_lines)
            if post_write_info:
                summary = (
                    f"{summary}\n\n[server] {post_write_info}" if summary
                    else f"[server] {post_write_info}"
                )
            return ToolError(
                message=msg,
                output=summary,
                brief="Write reverted (syntax error)",
            )

        if (
            params.mode == "overwrite"
            and file_existed
            and old_had_blocks
            and not conflict_note
        ):
            # Clean overwrite of a conflicted file resolves every block in it.
            get_conflict_history(self._session).invalidate_path(str(p))

        if params.mode == "append":
            headline = f"Appended to file: {rel_path}"
        elif file_existed:
            headline = f"Wrote file successfully: {rel_path}"
        else:
            headline = f"Created file successfully: {rel_path}"

        note_parts: list[str] = []
        if params.show_diff:
            diff_text = format_unified_diff(old_text, new_text, file_path_str)
            if diff_text:
                note_parts.append(f"Diff:\n{diff_text}")
        if _repair_diff:
            note_parts.append(f"JSON auto-repair diff:\n{_repair_diff}")
            note_parts.append("JSON was auto-repaired.")
        if fmt_error:
            first_line = (
                fmt_error.strip().splitlines()[0] if fmt_error.strip() else ""
            )
            note_parts.append(
                "Warning: format check reported an issue (file was written): "
                + first_line
            )
        if cache_only and cache_rel:
            record_cache_written(self._session, cache_rel)
            note_parts.append(cache_scope_note(cache_rel).strip())
        if conflict_note:
            note_parts.append(conflict_note)
        if _drift_note:
            note_parts.append(_drift_note)
        if out_encoding != "utf-8" or out_has_bom:
            bom_label = " with BOM" if out_has_bom else ""
            note_parts.append(f"Note: encoding preserved: {out_encoding}{bom_label}.")
        if fmt_note:
            note_parts.append(fmt_note)
        if rewrite_warning:
            note_parts.append(rewrite_warning)
        if scope_warning:
            note_parts.append(scope_warning)
        if notes:
            note_parts.extend(notes)
        if post_write_info:
            note_parts.append(f"[server] {post_write_info}")

        clean_notes = [s.strip() for s in note_parts if s and s.strip()]
        final_output = headline
        if clean_notes:
            final_output += "\n" + "\n".join(clean_notes)

        ok = ToolOk(
            output=final_output,
            message="",
            brief=headline,
        )
        ok.extras = {**(ok.extras or {}), "self_bounded": True}
        return ok


    async def _conflict_guard(
        self,
        display_path: str,
        old_text: str,
        new_content: str,
        mode: str,
        *,
        file_existed: bool,
        allow_conflicts: bool,
    ) -> tuple[ToolError | None, str, bool]:
        """Mode-aware conflict-marker guard (plan 24).

        Returns ``(error_or_None, warning_note, old_had_blocks)``. Refuses
        unless ``allow_conflicts=True``:
        - overwrite: new content still holding marker blocks;
        - append: appended content with markers, or a file that ends inside
          an unclosed conflict block (dangling opener).
        """
        old_lines = old_text.replace("\r\n", "\n").splitlines() if old_text else []
        old_blocks = scan_conflict_lines(old_lines, 1)
        old_had_blocks = bool(old_blocks)
        new_lines = new_content.replace("\r\n", "\n").splitlines()
        new_blocks = scan_conflict_lines(new_lines, 1)

        if mode == "append" and file_existed:
            dangling = find_dangling_openers(old_lines)
            if dangling and not allow_conflicts:
                lines_str = "\n".join(
                    f"  line {n}: {text}" for n, text in dangling
                )
                return (
                    ToolError(
                        message=(
                            f"Conflict markers detected in `{display_path}`; refusing to append: "
                            "the file ends inside an unclosed conflict block.\n"
                            f"{lines_str}\n"
                            "Resolve it first, or set allow_conflicts=True."
                        ),
                        brief="Conflict markers detected",
                    ),
                    "",
                    old_had_blocks,
                )
            if new_blocks and not allow_conflicts:
                return (
                    self._conflict_markers_error(display_path, new_blocks),
                    "",
                    old_had_blocks,
                )
            note = ""
            if new_blocks:
                note = (
                    f" Warning: appended content still contains {len(new_blocks)} "
                    "unresolved conflict marker block(s) (allow_conflicts=True)."
                )
            elif old_had_blocks:
                note = (
                    f" Note: `{display_path}` still contains {len(old_blocks)} unresolved "
                    "conflict marker block(s); the appended text was clean. "
                    "Resolve via `read <path>:conflicts` + "
                    '`write({ path: "conflict://<N>", content })`.'
                )
            return None, note, old_had_blocks

        # Overwrite mode (also covers brand-new files).
        if new_blocks and not allow_conflicts:
            return (
                self._conflict_markers_error(display_path, new_blocks),
                "",
                old_had_blocks,
            )
        note = ""
        if new_blocks:
            note = (
                f" Warning: written content still contains {len(new_blocks)} unresolved "
                "conflict marker block(s) (allow_conflicts=True)."
            )
        return None, note, old_had_blocks

    def _conflict_markers_error(
        self, display_path: str, blocks: list
    ) -> ToolError:
        found: list[tuple[int, str]] = []
        for block in blocks:
            found.append((block.start_line, "<<<<<<< marker block start"))
            found.append((block.end_line, ">>>>>>> marker block end"))
        lines_str = "\n".join(f"  line {n}: {text}" for n, text in found)
        return ToolError(
            message=(
                f"Conflict markers detected in `{display_path}`; refusing to write.\n"
                f"{lines_str}\n"
                f"{len(blocks)} unresolved conflict marker block(s) remain. "
                f"Resolve first (read `{display_path}:conflicts`, then write "
                'conflict://<N>), or set allow_conflicts=True.'
            ),
            brief="Conflict markers detected",
        )

    async def _dispatch_conflict_write(self, params: Params) -> ToolReturnValue:
        """Route conflict://<N> / conflict://* writes (plan 24)."""
        try:
            parsed = parse_conflict_uri(params.file_path)
        except ConflictError as e:
            return ToolError(message=e.message, brief="Invalid conflict URI")
        if parsed is None:
            return ToolError(
                message=f"Invalid conflict write path: `{params.file_path}`.",
                brief="Invalid path",
            )
        if parsed.scope is not None:
            return ToolError(
                message=(
                    f"conflict://{parsed.id}/{parsed.scope} is read-only — "
                    f'write to `conflict://{parsed.id}` instead.'
                ),
                brief="Conflict scope is read-only",
            )
        if parsed.id == "*":
            return await self._resolve_all_conflicts(params.content)
        return await self._resolve_single_conflict_by_id(parsed.id, params.content)

    async def _resolve_single_conflict_by_id(
        self, conflict_id: int, content: str
    ) -> ToolReturnValue:
        history = get_conflict_history(self._session)
        entry = history.get(conflict_id)
        if entry is None:
            return ToolError(
                message=(
                    f"Conflict #{conflict_id} not found. Ids register when `read` "
                    "surfaces a marker block; re-read the file for a current id."
                ),
                brief="Conflict not found",
            )
        p = KaosPath(entry.absolute_path)
        # The conflict-resolution write is a read-modify-write of a real file:
        # hold the same canonical path lock as write/edit for the whole
        # read -> splice -> write -> bookkeeping sequence.
        async with keyed_locks(file_lock_keys(p)):
            try:
                expanded = expand_content_tokens(content, entry)
            except ConflictError as e:
                return ToolError(message=e.message, brief="Token expansion failed")
            try:
                raw_bytes = await p.read_bytes()
                info = detect_file_encoding_info(raw_bytes)
                original_text = info.text.replace("\r\n", "\n").replace("\r", "\n")
            except Exception as e:
                return ToolError(
                    message=f"Cannot read {entry.display_path}: {e}",
                    brief="Read failed",
                )
            try:
                splice = splice_conflict(original_text, entry, expanded)
            except ConflictError as e:
                return ToolError(message=e.message, brief="Conflict splice failed")
            try:
                preserve = not info.lossy and looks_like_plausible_text(info.text)
                await _atomic_write_kaos_text(
                    p,
                    splice.text,
                    encoding=info.encoding if preserve else "utf-8",
                    has_bom=info.has_bom if preserve else False,
                    newline=(info.newline if preserve else "\n") or "\n",
                )
                record_tool_file_write(p, splice.text)
            except Exception as e:
                return ToolError(
                    message=f"Failed to write {entry.display_path}: {e}",
                    brief="Write failed",
                )
            post_write_info = await self._after_write_info(p)
            # Plan 25: conflict-resolution writes share the regular success path
            # hooks — post-write snapshot + FS-cache invalidation.
            with contextlib.suppress(Exception):
                record_content_snapshot(
                    self._session, str(p), splice.text, seen_lines=None
                )
            with contextlib.suppress(Exception):
                invalidate_fs_scan_after_write(str(p))
            with contextlib.suppress(Exception):
                await invalidate_retrieval_caches_after_write(self._work_dir, self._session, str(p))
            # Invalidate the resolved entry and stale duplicate registrations.
            history.invalidate(entry.id)
            for other in list(history.entries()):
                if (
                    other.absolute_path == entry.absolute_path
                    and other.id != entry.id
                    and conflict_regions_equal(other, entry)
                    and not conflict_region_present(splice.text, other)
                ):
                    history.invalidate(other.id)
            self._session.file_mtime.clean_file(entry.absolute_path)

            message = (
                f"Resolved conflict #{conflict_id} at line(s) L{entry.start_line}-"
                f"{entry.end_line} in {entry.display_path}."
            )
            trimmed = splice.trimmed_leading + splice.trimmed_trailing
            if trimmed:
                message += (
                    f" Note: dropped {trimmed} line(s) duplicating code adjacent to "
                    "the conflict region (boundary-echo repair)."
                )
            return ToolReturnValue(
                is_error=False,
                output="",
                message=merge_message(message, post_write_info),
                display=[],
            )

    async def _resolve_all_conflicts(self, content: str) -> ToolReturnValue:
        history = get_conflict_history(self._session)
        all_entries = history.entries()
        if not all_entries:
            return ToolError(
                message=(
                    "conflict:// has nothing to resolve — no conflicts are currently "
                    "registered. Re-read the file(s) with conflicts first."
                ),
                brief="No conflicts registered",
            )

        directives = parse_bulk_directives(content)
        if directives is not None:
            unknown = sorted(set(directives) - {e.id for e in all_entries})
            if unknown:
                return ToolError(
                    message=(
                        "Unknown conflict id(s) in bulk directives: "
                        f"{', '.join(f'#{i}' for i in unknown)}. "
                        "Re-read the file(s) to get current ids."
                    ),
                    brief="Unknown conflict ids",
                )
            targets = [e for e in all_entries if e.id in directives]
        else:
            targets = list(all_entries)

        # Group by file; splice bottom-up so earlier anchors stay valid.
        by_path: dict[str, list] = {}
        for entry in targets:
            by_path.setdefault(entry.absolute_path, []).append(entry)

        resolved_ids: list[int] = []
        failures: list[str] = []
        remaining: list[int] = []
        for absolute_path, file_entries in by_path.items():
            file_entries.sort(key=lambda e: e.start_line, reverse=True)
            # Per-file lock (one at a time) around that file's
            # read -> splice -> write -> bookkeeping.
            async with keyed_locks(file_lock_keys(KaosPath(absolute_path))):
                try:
                    p = KaosPath(absolute_path)
                    info = detect_file_encoding_info(await p.read_bytes())
                    text = info.text.replace("\r\n", "\n").replace("\r", "\n")
                    for entry in file_entries:
                        side = directives.get(entry.id) if directives else None
                        block_content = (
                            f"@{side}" if directives and side else content
                        )
                        expanded = expand_content_tokens(block_content, entry)
                        splice = splice_conflict(text, entry, expanded)
                        text = splice.text
                        resolved_ids.append(entry.id)
                    preserve = not info.lossy and looks_like_plausible_text(info.text)
                    await _atomic_write_kaos_text(
                        p,
                        text,
                        encoding=info.encoding if preserve else "utf-8",
                        has_bom=info.has_bom if preserve else False,
                        newline=(info.newline if preserve else "\n") or "\n",
                    )
                    record_tool_file_write(p, text)
                    self._session.file_mtime.clean_file(absolute_path)
                    # Plan 25: same hooks as the regular write success path.
                    with contextlib.suppress(Exception):
                        record_content_snapshot(
                            self._session, absolute_path, text, seen_lines=None
                        )
                    with contextlib.suppress(Exception):
                        invalidate_fs_scan_after_write(absolute_path)
                    with contextlib.suppress(Exception):
                        await invalidate_retrieval_caches_after_write(
                            self._work_dir, self._session, absolute_path
                        )
                except ConflictError as e:
                    failures.append(f"{absolute_path}: {e.message}")
                    resolved_ids = [
                        rid for rid in resolved_ids if rid not in {x.id for x in file_entries}
                    ]
                    remaining.extend(entry.id for entry in file_entries)
                except Exception as e:
                    failures.append(f"{absolute_path}: {e}")
                    resolved_ids = [
                        rid for rid in resolved_ids if rid not in {x.id for x in file_entries}
                    ]
                    remaining.extend(entry.id for entry in file_entries)

        for rid in resolved_ids:
            history.invalidate(rid)
        # Drop stale duplicate registrations of just-resolved blocks: same file,
        # identical region, and that region no longer present on disk.
        try:
            disk_texts: dict[str, str] = {}
            for absolute_path in by_path:
                async with keyed_locks(file_lock_keys(KaosPath(absolute_path))):
                    disk_raw = await KaosPath(absolute_path).read_bytes()
                    disk_texts[absolute_path] = detect_file_encoding_info(disk_raw).text
            for entry in list(history.entries()):
                disk = disk_texts.get(entry.absolute_path)
                if disk is None or entry.id in remaining:
                    continue
                resolved_here = [
                    e for e in targets
                    if e.absolute_path == entry.absolute_path
                ]
                if any(
                    conflict_regions_equal(entry, e)
                    and not conflict_region_present(disk, entry)
                    for e in resolved_here
                ):
                    history.invalidate(entry.id)
        except Exception:
            pass  # best-effort cleanup only

        if failures:
            message = (
                f"Bulk resolve finished with errors: resolved {len(resolved_ids)} conflict(s), "
                f"{len(failures)} file(s) failed (all-or-nothing per file)."
            )
            for failure in failures:
                message += f"\n- {failure}"
            if remaining:
                message += (
                    f" Remaining conflict ids: {', '.join(f'#{i}' for i in sorted(remaining))}."
                )
            return ToolReturnValue(
                is_error=True,
                output="",
                message=message,
                display=[],
            )
        message = (
            f"Resolved {len(resolved_ids)} conflict(s) across {len(by_path)} file(s): "
            f"{', '.join(f'#{i}' for i in sorted(resolved_ids))}."
        )
        leftover = [e.id for e in history.entries()]
        if leftover:
            message += (
                f" Still registered: {', '.join(f'#{i}' for i in sorted(leftover))}."
            )
        return ToolReturnValue(
            is_error=False,
            output="",
            message=message,
            display=[],
        )
