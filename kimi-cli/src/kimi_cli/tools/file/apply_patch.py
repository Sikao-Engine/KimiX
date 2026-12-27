"""Multi-file all-or-nothing unified-diff patch tool.

Registered as ``apply_patch`` with ``first_class = False`` (second class):
its schema stays out of the initial tool list, it is discoverable through
``tool_search``, and direct calls before discovery are rejected by the
toolset's second-class gate.

Transaction semantics:

1. Parse the unified diff and acquire sorted process-wide ``keyed_locks``
   across *all* target paths (deadlock-free, same keys as write/edit).
2. Validate every hunk in memory first — protected paths, workspace policy,
   auto-generated guards, UTF-8 decodability and conflict markers — so a bad
   hunk produces **zero disk writes**.
3. Snapshot the pre-edit bytes of every target.
4. Publish every file via :func:`atomic_write_bytes_async`; if any publish
   fails mid-transaction, previously published files are rolled back from the
   in-memory snapshots.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, override

import regex as _re
from pydantic import AliasChoices, BaseModel, Field

from kaos.path import KaosPath
from kimi_cli.session import Session
from kimi_cli.soul.agent import Runtime
from kimi_cli.soul.approval import Approval
from kimi_cli.tools.common import (
    detect_file_encoding_info,
    encode_text_preserving_format,
)
from kimi_cli.tools.concurrency import file_lock_keys, record_tool_file_write
from kimi_cli.tools.file import FileActions
from kimi_cli.tools.file.auto_generated import (
    assert_editable_file_content,
    build_auto_generated_error,
    detect_auto_generated_marker,
)
from kimi_cli.tools.file.edit_safety import create_edit_parse_guard
from kimi_cli.tools.file.fs_cache import invalidate_fs_scan_after_write
from kimi_cli.tools.file.scope_guard import (
    check_scope_allowlist,
    idempotent_patch_result,
    record_committed_patch,
    record_edit_artifact,
    record_out_of_scope_edit,
)
from kimi_cli.tools.file.snapshot_store import record_content_snapshot
from kimi_cli.tools.file.utils import (
    check_path_protected,
    is_local_kaos,
    resolve_vfs,
)
from kimi_cli.utils.diff import build_diff_blocks
from kimi_cli.utils.io import atomic_write_bytes, atomic_write_bytes_async
from kimi_cli.utils.keyed_lock import keyed_locks
from kimi_cli.utils.logging import logger
from kimi_cli.utils.path import (
    is_within_directory,
    is_within_workspace,
    kaos_path_from_tool_input,
    kaos_path_from_user_input,
)
from kimi_cli.vfs import VFS
from kosong.tooling import CallableTool2, DisplayBlock, ToolError, ToolOk, ToolReturnValue

_DESCRIPTION = (
    "Apply a standard unified diff patch across one or more files atomically. "
    "All hunks are validated in memory before any file is written; if a hunk "
    "fails or a write fails, nothing is changed (published files are rolled "
    "back). Supports creating files from --- /dev/null and deleting files to "
    "+++ /dev/null. Prefer this over whole-file rewrites for multi-file edits; "
    "pass patch_id to make retries idempotent."
)

_HUNK_HEADER = _re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_count>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_count>\d+))? @@"
)

_CONFLICT_MARKERS = ("<<<<<<<", "=======", ">>>>>>>")


class PatchError(ValueError):
    """Raised when a unified diff cannot be parsed or applied."""


@dataclass(slots=True)
class _Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    body: list[tuple[str, str]] = field(default_factory=list)
    marker_indices: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _FilePatch:
    old_path: str | None
    new_path: str | None
    target: str
    hunks: list[_Hunk] = field(default_factory=list)

    @property
    def is_new(self) -> bool:
        return self.old_path is None

    @property
    def is_delete(self) -> bool:
        return self.new_path is None


@dataclass(slots=True)
class _Plan:
    section: _FilePatch
    raw_path: str
    logical_path: KaosPath
    p: KaosPath
    display_path: str
    inside: bool = True
    existed: bool = False
    old_text: str = ""
    new_text: str | None = None  # None => delete
    pre_bytes: bytes | None = None
    new_bytes: bytes | None = None
    encoding: str = "utf-8"
    has_bom: bool = False
    newline: str | None = None
    outcome: str = ""

    @property
    def delete(self) -> bool:
        return self.new_text is None


def _clean_diff_path(raw: str) -> str | None:
    text = (raw or "").strip()
    if "\t" in text:
        text = text.split("\t", 1)[0].strip()
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        inner = text[1:-1]
        text = inner.replace('\\"', '"').replace("\\\\", "\\")
    if text == "/dev/null":
        return None
    if text.startswith(("a/", "b/")):
        text = text[2:]
    return text


def _parse_hunk(lines: list[str], idx: int) -> tuple[_Hunk, int]:
    header = _HUNK_HEADER.match(lines[idx])
    if header is None:
        raise PatchError(f"malformed hunk header: {lines[idx][:100]!r}")
    old_count = int(header.group("old_count")) if header.group("old_count") is not None else 1
    new_count = int(header.group("new_count")) if header.group("new_count") is not None else 1
    old_start = int(header.group("old_start"))
    new_start = int(header.group("new_start"))
    hunk = _Hunk(
        old_start=old_start,
        old_count=old_count,
        new_start=new_start,
        new_count=new_count,
    )
    idx += 1
    old_seen = 0
    new_seen = 0
    while idx < len(lines):
        line = lines[idx]
        if line.startswith("\\"):
            if hunk.body:
                hunk.marker_indices.add(len(hunk.body) - 1)
            idx += 1
            continue
        if old_seen >= old_count and new_seen >= new_count:
            break
        if not line:
            # Tolerate a context line whose single leading space was stripped.
            tag, text = " ", ""
        else:
            tag, text = line[0], line[1:]
        if tag == " ":
            old_seen += 1
            new_seen += 1
        elif tag == "-":
            old_seen += 1
        elif tag == "+":
            new_seen += 1
        else:
            raise PatchError(f"malformed hunk line: {line[:100]!r}")
        if old_seen > old_count or new_seen > new_count:
            raise PatchError(
                f"hunk body exceeds header counts at line {old_start},{new_start}"
            )
        hunk.body.append((tag, text))
        idx += 1
    while idx < len(lines) and lines[idx].startswith("\\"):
        if hunk.body:
            hunk.marker_indices.add(len(hunk.body) - 1)
        idx += 1
    if old_seen != old_count or new_seen != new_count:
        raise PatchError(
            f"hunk header counts mismatch (expected -{old_count}/+{new_count}, "
            f"got -{old_seen}/+{new_seen}) at @@ -{old_start},{old_count} +{new_start},{new_count} @@"
        )
    return hunk, idx


def parse_unified_patch(patch_text: str) -> list[_FilePatch]:
    """Parse a standard unified diff into per-file sections + hunks."""
    if not isinstance(patch_text, str) or not patch_text.strip():
        raise PatchError("patch is empty")
    lines = patch_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    sections: list[_FilePatch] = []
    idx = 0
    n = len(lines)
    while idx < n:
        line = lines[idx]
        if line.startswith("diff --git "):
            idx += 1
            continue
        if line.startswith("--- "):
            old_raw = line[4:]
            idx += 1
            if idx >= n or not lines[idx].startswith("+++ "):
                raise PatchError("'---' header without a matching '+++' header")
            new_raw = lines[idx][4:]
            idx += 1
            old_path = _clean_diff_path(old_raw)
            new_path = _clean_diff_path(new_raw)
            target = new_path if new_path is not None else old_path
            if target is None:
                raise PatchError("patch section has /dev/null for both --- and +++")
            hunks: list[_Hunk] = []
            while idx < n:
                current = lines[idx]
                if current.startswith("@@ "):
                    hunk, idx = _parse_hunk(lines, idx)
                    hunks.append(hunk)
                    continue
                if current.startswith("diff --git ") or current.startswith("--- "):
                    break
                if current.strip() == "":
                    idx += 1
                    continue
                if not hunks and current.startswith("Binary files "):
                    raise PatchError("binary patches are not supported")
                if not hunks and (
                    current.startswith("index ")
                    or current.startswith("new file mode")
                    or current.startswith("deleted file mode")
                    or current.startswith("old mode")
                    or current.startswith("new mode")
                    or current.startswith("similarity index")
                ):
                    idx += 1
                    continue
                if not hunks:
                    raise PatchError(f"unexpected line in patch: {current[:100]!r}")
                raise PatchError(f"unexpected line after hunk: {current[:100]!r}")
            if not hunks:
                raise PatchError(f"no hunks found for {target}")
            sections.append(
                _FilePatch(
                    old_path=old_path,
                    new_path=new_path,
                    target=target,
                    hunks=hunks,
                )
            )
            continue
        idx += 1
    if not sections:
        raise PatchError("no file sections found (expected '---'/'+++' unified diff headers)")
    return sections


def _apply_hunks(old_text: str, hunks: list[_Hunk], display_path: str) -> str:
    """Apply *hunks* to *old_text* in memory; raises :class:`PatchError`."""
    eol = "\r\n" if "\r\n" in old_text else "\n"
    had_trailing_nl = old_text.endswith(("\n", "\r"))
    if old_text == "":
        old_lines: list[str] = []
        had_trailing_nl = False
    else:
        raw_lines = old_text.split("\n")
        if raw_lines and raw_lines[-1] == "":
            raw_lines.pop()
        old_lines = [ln[:-1] if ln.endswith("\r") else ln for ln in raw_lines]

    cursor = 0
    out_lines: list[str] = []
    last_reaches_eof = False
    last_new_marker = False

    for hunk_index, hunk in enumerate(hunks):
        start = hunk.old_start if hunk.old_count == 0 else hunk.old_start - 1
        if start < cursor:
            raise PatchError(
                f"{display_path}: hunk #{hunk_index + 1} overlaps or is out of order "
                f"(starts at line {hunk.old_start})"
            )
        if start > len(old_lines) or start + hunk.old_count > len(old_lines):
            raise PatchError(
                f"{display_path}: hunk #{hunk_index + 1} at line {hunk.old_start} is out of "
                f"range (file has {len(old_lines)} lines)"
            )
        expected_old = [text for tag, text in hunk.body if tag in (" ", "-")]
        actual_old = old_lines[start : start + hunk.old_count]
        if actual_old != expected_old:
            message = _mismatch_detail(display_path, hunk_index, hunk, expected_old, actual_old)
            raise PatchError(message)
        out_lines.extend(old_lines[cursor:start])
        out_lines.extend(text for tag, text in hunk.body if tag in (" ", "+"))
        cursor = start + hunk.old_count
        last_reaches_eof = cursor == len(old_lines)
        last_new_index = -1
        for i in range(len(hunk.body) - 1, -1, -1):
            if hunk.body[i][0] in (" ", "+"):
                last_new_index = i
                break
        if last_new_index >= 0:
            last_new_marker = last_new_index in hunk.marker_indices
        else:
            last_new_marker = False

    out_lines.extend(old_lines[cursor:])

    if last_reaches_eof:
        trailing_nl = not last_new_marker
    else:
        trailing_nl = had_trailing_nl
    if not out_lines:
        return ""
    text = eol.join(out_lines)
    if trailing_nl:
        text += eol
    return text


def _mismatch_detail(
    display_path: str,
    hunk_index: int,
    hunk: _Hunk,
    expected: list[str],
    actual: list[str],
) -> str:
    first_line = 0
    for offset, (exp, act) in enumerate(zip(expected, actual, strict=False)):
        if exp != act:
            first_line = offset
            break
    else:
        first_line = min(len(expected), len(actual))
    exp_line = expected[first_line] if first_line < len(expected) else "<end of hunk>"
    act_line = actual[first_line] if first_line < len(actual) else "<end of file>"
    return (
        f"{display_path}: hunk #{hunk_index + 1} does not match the file at line "
        f"{hunk.old_start + first_line}.\n"
        f"  expected: {exp_line[:120]!r}\n"
        f"  actual:   {act_line[:120]!r}"
    )


def _find_conflict_markers(text: str) -> list[tuple[int, str]]:
    """Return ``(line, label)`` entries for complete conflict blocks only.

    Uses the strict state-machine scanner so standalone ``=======`` RST/Markdown
    underlines are not mistaken for conflict markers.
    """
    from kimi_cli.tools.file.conflict_detect import scan_conflict_lines

    blocks = scan_conflict_lines(text.replace("\r\n", "\n").splitlines())
    return [
        (b.start_line, f"<<<<<<< ... ======= ... >>>>>>> (L{b.start_line}-L{b.end_line})")
        for b in blocks
    ]


class Params(BaseModel):
    model_config = {"populate_by_name": True}

    patch: str = Field(
        validation_alias=AliasChoices("patch", "diff", "input"),
        description="Unified diff patch text (may cover multiple files). "
        "Supports --- /dev/null (new file) and +++ /dev/null (delete file).",
    )
    patch_id: str | None = Field(
        default=None,
        description=(
            "Optional idempotency key: repeating a patch_id that already "
            "committed successfully in this session returns success without "
            "re-applying."
        ),
    )
    justification: str | None = Field(
        default=None,
        description="Optional reason shown to the user in the approval prompt.",
    )
    allow_conflicts: bool = Field(
        default=False,
        description="Allow patch results that still contain conflict markers.",
    )
    allow_auto_generated: bool = Field(
        default=False,
        description=(
            "Allow patching files that appear to be auto-generated "
            "(overrides the generated-file guard)."
        ),
    )


class ApplyPatch(CallableTool2[Params]):
    """Second-class multi-file atomic unified-diff patch tool."""

    name: str = "apply_patch"
    first_class: ClassVar[bool] = False
    brief_description: ClassVar[str] = "Apply a unified-diff patch across files atomically."
    description: str = _DESCRIPTION
    params: type[Params] = Params

    def __init__(
        self,
        runtime: Runtime,
        approval: Approval | None = None,
        session: Session | None = None,
        vfs: VFS | None = None,
    ) -> None:
        super().__init__()
        self._work_dir = runtime.builtin_args.KIMI_WORK_DIR
        self._additional_dirs = runtime.additional_dirs
        self._approval = approval
        self._session = session if session is not None else getattr(runtime, "session", None)
        self._vfs = vfs

    def _validate_target(
        self, raw_path: str, logical_path: KaosPath
    ) -> tuple[ToolError | None, bool]:
        resolved = logical_path.canonical()
        original_is_absolute = kaos_path_from_user_input(raw_path).is_absolute()
        inside = is_within_workspace(resolved, self._work_dir, self._additional_dirs)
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
        protected_paths: Any = None
        if self._session is not None:
            with contextlib.suppress(Exception):
                protected_paths = self._session.custom_config.get(
                    "config_json", {}
                ).get("protected_write_paths")
        if protected_paths:
            matched = check_path_protected(resolved, protected_paths, self._work_dir)
            if matched:
                return (
                    ToolError(
                        message=(
                            f"Patching `{logical_path}` is blocked by protected path "
                            f"rule: `{matched}`."
                        ),
                        brief="Protected path",
                    ),
                    False,
                )
        return None, inside

    @override
    async def __call__(self, params: Params) -> ToolReturnValue:
        # Idempotency first: a retried patch_id must succeed even though the
        # file content already changed on the first application.
        if self._session is not None:
            replay = idempotent_patch_result(self._session, params.patch_id)
            if replay is not None:
                return replay
        try:
            sections = parse_unified_patch(params.patch)
        except PatchError as exc:
            return ToolError(message=f"Invalid patch: {exc}", brief="Invalid patch")
        except Exception as exc:
            return ToolError(message=f"Invalid patch: {exc}", brief="Invalid patch")

        try:
            # Resolve + validate all target paths up front (no disk writes).
            plans: list[_Plan] = []
            seen_targets: set[str] = set()
            for section in sections:
                raw_path = section.target
                if "://" in raw_path:
                    return ToolError(
                        message=f"Invalid patch target path: `{raw_path}`.",
                        brief="Invalid path",
                    )
                logical_path = kaos_path_from_tool_input(raw_path, self._work_dir)
                err, inside = self._validate_target(raw_path, logical_path)
                if err is not None:
                    return err
                p = await resolve_vfs(
                    raw_path, self._vfs, for_write=True, work_dir=self._work_dir
                )
                display = str(logical_path).replace("\\", "/")
                key = str(logical_path.canonical())
                if key in seen_targets:
                    return ToolError(
                        message=f"Patch contains duplicate file sections for `{display}`.",
                        brief="Duplicate patch target",
                    )
                seen_targets.add(key)
                plans.append(
                    _Plan(
                        section=section,
                        raw_path=raw_path,
                        logical_path=logical_path,
                        p=p,
                        display_path=display,
                        inside=inside,
                    )
                )

            lock_keys = sorted(
                {
                    lock_key
                    for plan in plans
                    for lock_key in file_lock_keys(plan.logical_path, plan.p)
                }
            )
            async with keyed_locks(lock_keys):
                return await self._execute_locked(plans, params)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("apply_patch failed: {error}", error=exc)
            return ToolError(
                message=f"Failed to apply patch: {exc}",
                brief="Patch failed",
            )

    async def _execute_locked(
        self, plans: list[_Plan], params: Params
    ) -> ToolReturnValue:
        # ── 1. Validate every hunk in memory (zero disk writes) ──────────
        for plan in plans:
            section = plan.section
            try:
                exists = await plan.p.exists()
            except Exception:
                exists = False
            if await plan.p.is_dir():
                return ToolError(
                    message=f"`{plan.display_path}` is a directory, not a file.",
                    brief="Path is a directory",
                )
            old_text = ""
            plan.pre_bytes = None
            if exists:
                try:
                    raw_bytes = await plan.p.read_bytes()
                except FileNotFoundError:
                    exists = False
                    raw_bytes = b""
                except OSError as exc:
                    return ToolError(
                        message=f"Cannot read `{plan.display_path}`: {exc}",
                        brief="Read failed",
                    )
                if exists:
                    info = detect_file_encoding_info(raw_bytes)
                    is_utf16_or_32 = info.encoding in (
                        "utf-16-le",
                        "utf-16-be",
                        "utf-32-le",
                        "utf-32-be",
                    )
                    if (not is_utf16_or_32 and b"\x00" in raw_bytes[:8192]) or info.lossy:
                        return ToolError(
                            message=(
                                f"`{plan.display_path}` could not be decoded losslessly "
                                "as UTF-8, UTF-16/32, or a known local text encoding "
                                "(binary or unsupported encoding); convert it to UTF-8 "
                                "before applying a patch."
                            ),
                            brief="Encoding not supported",
                        )
                    old_text = info.text.replace("\r\n", "\n").replace("\r", "\n")
                    plan.pre_bytes = raw_bytes
                    plan.encoding = info.encoding
                    plan.has_bom = info.has_bom
                    plan.newline = info.newline
            if not exists and not section.is_new:
                return ToolError(
                    message=(
                        f"Cannot apply patch: `{plan.display_path}` does not exist "
                        "(use --- /dev/null to create a new file)."
                    ),
                    brief="File not found",
                )
            plan.existed = exists
            plan.old_text = old_text
            if exists and self._session is not None and not params.allow_auto_generated:
                gen_err = assert_editable_file_content(
                    old_text, plan.display_path, session=self._session
                )
                if gen_err is not None:
                    return gen_err
            if section.is_delete:
                if not exists:
                    return ToolError(
                        message=f"Cannot delete `{plan.display_path}`: file does not exist.",
                        brief="File not found",
                    )
                plan.new_text = None
                plan.outcome = "deleted"
            else:
                try:
                    new_text = _apply_hunks(old_text, section.hunks, plan.display_path)
                except PatchError as exc:
                    return ToolError(
                        message=f"Patch rejected (no files were modified): {exc}",
                        brief="Patch does not apply",
                    )
                if (
                    self._session is not None
                    and not params.allow_auto_generated
                    and not exists
                ):
                    marker = detect_auto_generated_marker(new_text, plan.raw_path)
                    if marker:
                        return build_auto_generated_error(plan.display_path, marker)
                if not params.allow_conflicts:
                    markers = _find_conflict_markers(new_text)
                    if markers:
                        lines_str = "\n".join(
                            f"  line {n}: {text}" for n, text in markers[:10]
                        )
                        return ToolError(
                            message=(
                                f"Patch for `{plan.display_path}` would leave conflict "
                                f"markers in the file; refusing to apply.\n{lines_str}\n"
                                "Resolve the conflict or pass allow_conflicts=true."
                            ),
                            brief="Conflict markers detected",
                        )
                plan.new_text = new_text
                plan.outcome = "created" if not exists else "patched"
            # Pre-encode in original format before any file is written so an
            # unrepresentable character aborts cleanly with zero partial writes.
            if plan.new_text is not None and not plan.delete:
                nl = plan.newline if plan.newline in ("\r\n", "\n", "\r") else None
                try:
                    plan.new_bytes = encode_text_preserving_format(
                        plan.new_text, plan.encoding, plan.has_bom, nl
                    )
                except UnicodeEncodeError as exc:
                    bad_chars = plan.new_text[exc.start : exc.end]
                    return ToolError(
                        message=(
                            f"Cannot apply patch to `{plan.display_path}` in original "
                            f"encoding `{plan.encoding}` without data loss: character(s) "
                            f"{bad_chars!r} cannot be represented in {plan.encoding}. "
                            f"Convert the file to UTF-8 first, or adjust the patch to "
                            f"use characters representable in {plan.encoding}. ({exc})"
                        ),
                        brief="Patch encoding error",
                    )

        # ── 2. Approval (all files in one prompt) ─────────────────────────
        if self._approval is not None and plans:
            display_blocks: list[DisplayBlock] = []
            for plan in plans:
                new_for_diff = plan.new_text if plan.new_text is not None else ""
                try:
                    blocks = await build_diff_blocks(
                        plan.display_path, plan.old_text, new_for_diff
                    )
                except Exception:
                    blocks = []
                display_blocks.extend(blocks)
            names = ", ".join(plan.display_path for plan in plans[:5])
            if len(plans) > 5:
                names += f", … (+{len(plans) - 5} more)"
            prompt = f"Apply patch to {len(plans)} file(s): {names}"
            if params.justification:
                prompt += f" — {params.justification}"
            action = (
                FileActions.EDIT
                if all(plan.inside for plan in plans)
                else FileActions.EDIT_OUTSIDE
            )
            result = await self._approval.request(
                self.name,
                action,
                prompt,
                display=display_blocks,
            )
            if not result:
                return result.rejection_error()

        # ── 3. Snapshot pre-edit bytes + publish atomically ───────────────
        if self._session is not None:
            for plan in plans:
                with contextlib.suppress(Exception):
                    from kimi_cli.soul.fs_checkpoint import record_pre_edit_for_session

                    record_pre_edit_for_session(self._session, str(plan.p))
                if plan.existed:
                    with contextlib.suppress(Exception):
                        record_content_snapshot(
                            self._session, str(plan.p), plan.old_text, seen_lines=None
                        )

        published: list[_Plan] = []
        failed_display = "target"
        try:
            for plan in plans:
                failed_display = plan.display_path
                if plan.delete:
                    target = Path(str(plan.p))
                    target.unlink()
                    published.append(plan)
                    continue
                assert plan.new_text is not None
                data = (
                    plan.new_bytes
                    if plan.new_bytes is not None
                    else plan.new_text.encode("utf-8")
                )
                if is_local_kaos():
                    target = Path(str(plan.p))
                    if not target.parent.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                    await atomic_write_bytes_async(target, data)
                else:
                    await plan.p.write_bytes(data)
                published.append(plan)
        except Exception as exc:
            rolled_back = await self._rollback(published)
            return ToolError(
                message=(
                    f"Patch failed while publishing `{failed_display}`: {exc}. "
                    f"Rolled back {rolled_back} previously published file(s); "
                    "no changes were kept."
                ),
                brief="Patch failed (rolled back)",
            )

        # ── 4. Post-publish bookkeeping (failure-isolated) ────────────────
        notes: list[str] = []
        warnings: list[str] = []
        written_paths: list[str] = []
        reverted_paths: list[str] = []
        for plan in plans:
            try:
                if plan.new_text is not None:
                    written_paths.append(str(plan.p))
                    try:
                        from .formatter import maybe_format_file

                        fmt_outcome = await maybe_format_file(
                            self._session,
                            self._work_dir,
                            plan.p,
                            plan.old_text,
                            plan.new_text,
                        )
                        if fmt_outcome.changed and fmt_outcome.formatted_text is not None:
                            plan.new_text = fmt_outcome.formatted_text
                        if fmt_outcome.note:
                            notes.append(fmt_outcome.note)
                    except Exception:
                        pass
                    record_tool_file_write(plan.p, plan.new_text)
                if self._session is not None:
                    with contextlib.suppress(Exception):
                        record_content_snapshot(
                            self._session,
                            str(plan.p),
                            plan.new_text if plan.new_text is not None else "",
                            seen_lines=None,
                        )
                    with contextlib.suppress(Exception):
                        invalidate_fs_scan_after_write(str(plan.p))
                    try:
                        from kimi_cli.tools.file.fs_cache import (
                            invalidate_retrieval_caches_after_write,
                        )

                        await invalidate_retrieval_caches_after_write(
                            self._work_dir, self._session, str(plan.p)
                        )
                    except Exception:
                        pass
                    record_edit_artifact(
                        self._session,
                        path=plan.display_path,
                        before_text=plan.old_text,
                        after_text=(
                            plan.new_text if plan.new_text is not None else ""
                        ),
                        patch_id=params.patch_id,
                        tool="apply_patch",
                    )
                    warning = check_scope_allowlist(
                        self._work_dir,
                        self._session,
                        plan.p,
                        display_path=plan.display_path,
                    )
                    if warning:
                        warnings.append(warning)
                        record_out_of_scope_edit(
                            self._session, plan.display_path, warning
                        )
                if plan.new_text is not None:
                    guard = create_edit_parse_guard(
                        self._session,
                        variant="apply_patch",
                        arg={"patch_id": params.patch_id},
                    )
                    if not plan.existed:
                        guard.mark_created(str(plan.logical_path))
                    await guard.observe_applied(
                        str(plan.logical_path), plan.old_text, plan.new_text
                    )
                    gate_notes = await guard.finish(
                        revert_on_failure=not getattr(params, "allow_conflicts", False)
                    )
                    if guard.reverted:
                        reverted_paths.append(plan.display_path)
                        notes.append(
                            f"NOT applied: `{plan.display_path}` would not parse "
                            "after this patch, so it was reverted to its previous content."
                        )
                        # The file on disk is back to the old text: keep the
                        # write-tracking / snapshots consistent with it, or a
                        # later stale-anchor edit refuses a correct edit.
                        old_text = plan.old_text or ""
                        with contextlib.suppress(Exception):
                            record_tool_file_write(plan.p, old_text)
                        if self._session is not None:
                            with contextlib.suppress(Exception):
                                record_content_snapshot(
                                    self._session,
                                    str(plan.p),
                                    old_text,
                                    seen_lines=None,
                                )
                    notes.extend(gate_notes)
            except Exception as exc:
                logger.debug("apply_patch bookkeeping failed: {error}", error=str(exc))

        if written_paths:
            try:
                from .session_bridge import after_tool

                bridge_info = await after_tool(
                    self.name,
                    "edit",
                    path=written_paths[0] if len(written_paths) == 1 else None,
                    paths=written_paths if len(written_paths) > 1 else None,
                    cwd=str(self._work_dir) if self._work_dir is not None else None,
                )
                if bridge_info:
                    notes.append(bridge_info)
            except Exception:
                pass

        if self._session is not None:
            record_committed_patch(
                self._session,
                params.patch_id,
                tool=self.name,
                path=", ".join(plan.display_path for plan in plans[:5]),
                message=f"Applied patch to {len(plans)} file(s)",
            )

        lines = [f"Applied patch to {len(plans)} file(s):"]
        for plan in plans:
            if plan.delete:
                lines.append(f"- {plan.display_path} (deleted)")
            else:
                size = len((plan.new_text or "").encode("utf-8"))
                lines.append(f"- {plan.display_path} ({plan.outcome}, {size} bytes)")
        if params.patch_id:
            lines.append(f"patch_id: {params.patch_id}")
        for warning in warnings:
            lines.append("")
            lines.append(warning)
        for note in notes:
            lines.append("")
            lines.append(note)
        if reverted_paths:
            return ToolError(
                output="",
                message="\n".join(lines),
                brief="Patch reverted (syntax error)",
            )
        return ToolOk(
            output="",
            message="\n".join(lines),
            brief="Patch applied",
        )

    async def _rollback(self, published: list[_Plan]) -> int:
        """Restore previously published files from in-memory snapshots."""
        restored = 0
        for plan in reversed(published):
            try:
                path = Path(str(plan.p))
                if plan.existed and plan.pre_bytes is not None:
                    if is_local_kaos():
                        await asyncio.to_thread(
                            atomic_write_bytes, path, plan.pre_bytes
                        )
                    else:
                        await asyncio.to_thread(path.write_bytes, plan.pre_bytes)
                    restored += 1
                else:
                    # Newly created file: remove it.
                    with contextlib.suppress(Exception):
                        await asyncio.to_thread(path.unlink)
                    restored += 1
            except Exception as exc:
                logger.warning(
                    "apply_patch rollback failed for {path}: {error}",
                    path=plan.display_path,
                    error=str(exc),
                )
        return restored


__all__ = [
    "ApplyPatch",
    "Params",
    "PatchError",
    "parse_unified_patch",
]
