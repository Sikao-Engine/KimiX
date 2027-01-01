"""Replace-mode executor for the multi-mode edit tool."""

from __future__ import annotations

import asyncio
import contextlib
from stat import S_ISREG
from typing import Any

import pendulum
from rapidfuzz import fuzz, process

from kimi_cli.tools.concurrency import (
    file_lock_keys,
    is_last_tool_file_write,
    record_tool_file_write,
)
from kimi_cli.tools.display import DisplayBlock
from kimi_cli.tools.file import FileActions
from kimi_cli.tools.file.auto_generated import assert_editable_file_content
from kimi_cli.tools.file.conflict_detect import (
    get_conflict_history,
    scan_conflict_lines,
)
from kimi_cli.tools.file.edit.params import EditParams, ReplaceEditItem
from kimi_cli.tools.file.edit_safety import create_edit_parse_guard
from kimi_cli.tools.file.fs_cache import invalidate_fs_scan_after_write
from kimi_cli.tools.file.session_bridge import merge_message
from kimi_cli.tools.file.utils import workspace_rel_path
from kimi_cli.tools.file.snapshot_store import (
    detect_line_ending,
    get_file_snapshot_store,
    record_content_snapshot,
)
from kimi_cli.utils.diff import build_diff_blocks
from kimi_cli.utils.keyed_lock import keyed_locks
from kimi_cli.utils.logging import logger
from kimi_cli.utils.path import is_within_directory
from kosong.tooling import ToolError, ToolOk, ToolReturnValue

from ..base import BaseEditTool
from ..params import EditMode

_BASE_DESCRIPTION = (
    "Edit an existing text file by replacing exact text. When copying from read output, "
    "omit the '<line>: ' prefix and preserve exact indentation. old_string must match "
    "exactly once unless replace_all is true: multiple matches fail with their line "
    "numbers, and a miss fails with the closest matching lines instead of guessing. "
    "old_string must be non-empty and differ from new_string. LF and CRLF in "
    "old_string/new_string are matched against the file, and the file's prevailing "
    "line-ending style is preserved. Concurrent edits to the same file are serialized."
)


def _dedent_block(text: str) -> list[str]:
    """Return *text*'s lines with trailing whitespace stripped and the block's
    common leading indentation removed (line endings normalized)."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    indents = [len(line) - len(line.lstrip(" \t")) for line in lines if line]
    minimum = min(indents) if indents else 0
    if minimum <= 0:
        return lines
    return [line[minimum:] if len(line) >= minimum else line.lstrip() for line in lines]


class ReplaceModeExecutor:
    """Executor for literal-replace edits with fuzzy fallback."""

    mode: EditMode = "replace"
    description: str = _BASE_DESCRIPTION

    def __init__(self, tool: BaseEditTool | None = None) -> None:
        self._tool = tool

    def _normalize_line_endings(self, text: str) -> str:
        """Normalize \\r\\n to \\n for comparison."""
        return text.replace("\r\n", "\n")

    def _find_similar(self, target: str, content: str, cutoff: float = 75.0) -> str | None:
        """Find the most similar line or chunk in content to target."""
        norm_target = self._normalize_line_endings(target)
        norm_content = self._normalize_line_endings(content)
        lines = norm_content.splitlines()
        if not lines:
            return None

        def _best(candidates: list[str]) -> str | None:
            result = process.extractOne(norm_target, candidates, scorer=fuzz.ratio)
            if result and result[1] >= cutoff:
                return result[0]
            return None

        match = _best(lines)
        if match is not None:
            return match

        target_lines = norm_target.splitlines()
        target_line_count = len(target_lines)
        if target_line_count > 1 and len(lines) >= target_line_count:
            windows = [
                "\n".join(lines[i : i + target_line_count])
                for i in range(len(lines) - target_line_count + 1)
            ]
            return _best(windows)

        return None

    def _try_strip_match(self, content: str, old: str, new: str) -> str | None:
        """Try to find *old* inside any line of *content* ignoring leading/trailing whitespace."""
        old_stripped = old.strip()
        if not old_stripped:
            return None

        for line in content.splitlines(keepends=True):
            line_core = line.rstrip("\n").rstrip("\r")
            idx = line_core.find(old_stripped)
            if idx != -1:
                prefix = line_core[:idx]
                suffix = line_core[idx + len(old_stripped) :]
                ending = ""
                if line.endswith("\r\n"):
                    ending = "\r\n"
                elif line.endswith("\n"):
                    ending = "\n"
                elif line.endswith("\r"):
                    ending = "\r"
                new_line = prefix + new + suffix + ending
                return content.replace(line, new_line, 1)
        return None

    def _find_best_fuzzy_match(
        self, target: str, content: str, cutoff: float = 95.0
    ) -> tuple[str, float] | None:
        """Find the best acceptable fuzzy match of *target* in *content*.

        A candidate is only accepted when replacing it cannot silently shift
        code around (the fuzzy fallback swaps the whole matched chunk for
        ``new``):

        * a **single-line** candidate with ``fuzz.ratio >= cutoff`` (default
          95, raised from 75: "helo world" is 95.2%, T30's broken edit was 90%);
        * a **multi-line** candidate only when it is an exact text match after
          removing the block's common indentation and trailing whitespace — a
          pure indentation drift.  T02 (97%), T06 (98%) and T30 (90%) were all
          multi-line matches whose inner indentation did not line up with the
          file, and all three produced syntax errors;
        * never an ambiguous tie: two windows with the same best score are
          refused instead of guessing (the old code silently picked the first).
        """
        norm_target = self._normalize_line_endings(target)
        norm_content = self._normalize_line_endings(content)

        candidates: list[tuple[float, str]] = []

        target_lines = norm_target.splitlines()
        target_line_count = len(target_lines)

        original_lines = content.splitlines()
        norm_lines = norm_content.splitlines()

        if target_line_count == 1:
            for orig_line, norm_line in zip(original_lines, norm_lines, strict=False):
                score = fuzz.ratio(norm_target, norm_line)
                if score >= cutoff:
                    candidates.append((score, orig_line))
        else:
            dedented_target = _dedent_block(norm_target)
            for i in range(len(norm_lines) - target_line_count + 1):
                window = "\n".join(norm_lines[i : i + target_line_count])
                if _dedent_block(window) != dedented_target:
                    continue
                score = fuzz.ratio(norm_target, window)
                candidates.append(
                    (score, "\n".join(original_lines[i : i + target_line_count]))
                )

        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_original = candidates[0]
        if len(candidates) > 1 and best_score - candidates[1][0] < 0.01:
            return None
        return best_original, best_score

    def _apply_replace_all(
        self,
        content: str,
        norm_content: str,
        norm_old: str,
        norm_new: str,
        edit: ReplaceEditItem,
    ) -> tuple[str, int, str | None]:
        """Apply a replace-all edit using exact matching only."""
        if edit.max_replacements is not None:
            count = 0
            result = norm_content
            while count < edit.max_replacements:
                idx = result.find(norm_old)
                if idx == -1:
                    break
                result = result[:idx] + norm_new + result[idx + len(norm_old) :]
                count += 1
            if count == 0:
                return content, 0, self._find_similar(edit.old, content)
            return result, count, None

        count = norm_content.count(norm_old)
        if count == 0:
            return content, 0, self._find_similar(edit.old, content)
        return norm_content.replace(norm_old, norm_new), count, None

    def _apply_fuzzy_fallback(
        self,
        content: str,
        norm_content: str,
        norm_old: str,
        norm_new: str,
        edit: ReplaceEditItem,
    ) -> tuple[str, int, str | None]:
        """Fallback chain for fuzzy mode after an exact single match fails."""
        strip_result = self._try_strip_match(content, edit.old, edit.new)
        if strip_result is not None and strip_result != content:
            return strip_result, 1, None

        fuzzy = self._find_best_fuzzy_match(edit.old, content)
        if fuzzy is not None:
            matched_text, score = fuzzy
            new_content = norm_content.replace(
                self._normalize_line_endings(matched_text), norm_new, 1
            )
            # Only count the replacement when it actually changes the
            # content: a fuzzy match whose text already equals the
            # replacement is a silent no-op and must not be reported as
            # a successful edit.
            if new_content != norm_content:
                suggestion = f"fuzzy-matched at {score:.0f}%: '{matched_text[:80]}'"
                return new_content, 1, suggestion

        return content, 0, self._find_similar(edit.old, content)

    def _apply_edit_detail(
        self, content: str, edit: ReplaceEditItem
    ) -> tuple[str, int, str | None, str | None]:
        """Apply one edit with a structured error kind.

        Returns ``(new_content, count, error_kind, note)`` where ``error_kind`` is
        one of ``None``, ``"not_found"``, ``"ambiguous"``, ``"empty"``, ``"identical"``.
        """
        if edit.old == "":
            return content, 0, "empty", None

        norm_content = self._normalize_line_endings(content)
        norm_old = self._normalize_line_endings(edit.old)
        norm_new = self._normalize_line_endings(edit.new)

        if edit.old == edit.new or norm_old == norm_new:
            return content, 0, "identical", None

        if edit.replace_all:
            nc, n, _sugg = self._apply_replace_all(
                content, norm_content, norm_old, norm_new, edit
            )
            if n <= 0:
                return content, 0, "not_found", None
            return nc, n, None, None

        occurrences = norm_content.count(norm_old)
        if occurrences > 1:
            return content, 0, "ambiguous", None
        if occurrences == 1:
            nc = norm_content.replace(norm_old, norm_new, 1)
            if nc == norm_content:
                return content, 0, "identical", None
            return nc, 1, None, None

        if edit.match_mode == "fuzzy":
            nc, n, suggestion = self._apply_fuzzy_fallback(
                content, norm_content, norm_old, norm_new, edit
            )
            if n > 0 and nc != content:
                fuzzy_note = (
                    suggestion if suggestion and "fuzzy-matched" in suggestion else None
                )
                return nc, n, None, fuzzy_note

        return content, 0, "not_found", None

    def _apply_edit(self, content: str, edit: ReplaceEditItem) -> tuple[str, int, str | None]:
        """Legacy 3-tuple wrapper around :meth:`_apply_edit_detail`.

        Returns ``(new_content, replacements_made, suggestion_or_None)``.
        """
        nc, n, kind, note = self._apply_edit_detail(content, edit)
        if kind is None:
            return nc, n, note
        if kind == "ambiguous":
            norm_old = self._normalize_line_endings(edit.old)
            occurrences = self._normalize_line_endings(content).count(norm_old)
            return content, 0, (
                f"ambiguous match: the old string occurs {occurrences} times; "
                "include more surrounding context or pass replace_all=true"
            )
        if kind == "not_found":
            return content, 0, self._find_similar(edit.old, content)
        return content, 0, None

    def _format_matches_hint(
        self, content: str, old: str, max_items: int = 5
    ) -> str:
        """Format up to 5 matching line snippets plus `... and R more lines`."""
        norm_content = self._normalize_line_endings(content)
        norm_old = self._normalize_line_endings(old)
        if not norm_old:
            return ""
        total = norm_content.count(norm_old)
        out: list[str] = []
        pos = 0
        step = max(1, len(norm_old))
        for _ in range(min(total, max_items)):
            idx = norm_content.find(norm_old, pos)
            if idx == -1:
                break
            line_no = norm_content.count("\n", 0, idx) + 1
            ls = norm_content.rfind("\n", 0, idx) + 1
            le = norm_content.find("\n", idx)
            if le == -1:
                le = len(norm_content)
            snippet = norm_content[ls:le].strip()[:120]
            out.append(f"{line_no}: {snippet}")
            pos = idx + step
        remaining = total - len(out)
        if remaining > 0:
            noun = "line" if remaining == 1 else "lines"
            out.append(f"... and {remaining} more {noun}")
        return "\n".join(out)

    def _closest_lines_window(
        self,
        content: str,
        old: str,
        max_lines: int = 12,
        scan_cap: int = 20_000,
        cutoff: float = 50.0,
    ) -> str | None:
        """Find the best matching line window via rapidfuzz line voting.

        Scans at most ``scan_cap`` lines, votes candidate window offsets from
        whitespace-normalized line matches, and emits at most ``max_lines`` lines
        (each ``<L>: <line <= 200 chars>``) when best window confidence >= cutoff.
        """
        norm_content = self._normalize_line_endings(content)
        lines = norm_content.split("\n")[:scan_cap]
        if not lines or not old.strip():
            return None
        target_lines = [
            ln.strip()
            for ln in self._normalize_line_endings(old).split("\n")
            if ln.strip()
        ][:12]
        if not target_lines:
            return None

        file_stripped = [ln.strip() for ln in lines]
        n_target = len(target_lines)
        votes: dict[int, float] = {}
        if n_target == 1:
            hits = process.extract(
                target_lines[0],
                file_stripped,
                scorer=fuzz.ratio,
                limit=20,
                score_cutoff=cutoff,
            )
            for _choice, score, idx in hits:
                w = max(0, min(int(idx) - 1, len(lines) - 1))
                votes[w] = votes.get(w, 0.0) + float(score)
        else:
            for ti, t in enumerate(target_lines):
                hits = process.extract(
                    t,
                    file_stripped,
                    scorer=fuzz.ratio,
                    limit=5,
                    score_cutoff=max(0.0, cutoff - 5.0),
                )
                for _choice, score, j in hits:
                    w = int(j) - ti
                    if 0 <= w < len(lines):
                        votes[w] = votes.get(w, 0.0) + float(score) / n_target

        if votes:
            top_starts = sorted(votes, key=lambda k: votes[k], reverse=True)[:8]
            best_w = top_starts[0]
            best_avg = -1.0
            for w in top_starts:
                scores = [
                    fuzz.ratio(t, file_stripped[w + ti]) if 0 <= w + ti < len(lines) else 0.0
                    for ti, t in enumerate(target_lines)
                ]
                avg = sum(scores) / n_target if scores else 0.0
                if avg > best_avg:
                    best_avg = avg
                    best_w = w
            if best_avg < cutoff:
                return None
            start = best_w
        else:
            return None

        start = max(0, min(start, max(0, len(lines) - 1)))
        win_len = min(max_lines, max(len(old.splitlines()), 5))
        end = min(len(lines), start + win_len)
        if start >= end:
            return None
        return "\n".join(
            f"{start + k + 1}: {ln[:200]}" for k, ln in enumerate(lines[start:end])
        )

    def _not_found_hint(self, content: str, old: str, new: str) -> str:
        """Already-applied note or closest-lines hint for a 0-match failure."""
        norm_new = self._normalize_line_endings(new)
        if len(new.strip()) >= 20 and norm_new in self._normalize_line_endings(content):
            return "Note: new_string is already in the file, so this edit may already be applied."
        window = self._closest_lines_window(content, old)
        if window:
            return f"The closest lines in the file:\n{window}"
        return ""

    def _try_snapshot_recovery(
        self,
        session: Any,
        absolute_path: str,
        live_content: str,
        edits: list[ReplaceEditItem],
    ) -> tuple[str, int, str] | None:
        """Plan 25 M4: apply edits against the recorded snapshot head.

        Returns (new_content, replacements, recorded_at_str) when the live
        file drifted and every edit's old string matches exactly in the
        recorded version; None otherwise.  Recovered text re-applies the
        live file's dominant line ending.
        """
        try:
            store = get_file_snapshot_store(session)
            candidates = store.versions(absolute_path)
        except Exception:
            return None
        # Scan recorded versions newest-first; skip the drifted live text.
        live_norm = self._normalize_line_endings(live_content)
        head = None
        for version in candidates:
            if version.text != live_norm:
                head = version
                break
        if head is None:
            return None
        base = head.text
        total = 0
        for edit in edits:
            if not edit.old or edit.old == edit.new:
                continue
            norm_base = self._normalize_line_endings(base)
            norm_old = self._normalize_line_endings(edit.old)
            if norm_old not in norm_base:
                return None  # any unmatched edit aborts recovery
            count = norm_base.count(norm_old)
            if edit.replace_all:
                base = norm_base.replace(norm_old, self._normalize_line_endings(edit.new))
                total += count
            else:
                base = norm_base.replace(norm_old, self._normalize_line_endings(edit.new), 1)
                total += 1
        if total == 0:
            return None
        if base == live_norm:
            # Replaying the edits against the recorded snapshot only
            # reproduced the live file's current content (e.g. the exact
            # same edit was applied earlier): nothing would change, so the
            # recovery must not report phantom replacements.
            return None
        # Re-apply the live file's line endings.
        ending = detect_line_ending(live_content)
        base = base.replace("\n", ending)
        rec = pendulum.from_timestamp(head.recorded_at).to_iso8601_string()
        return base, total, rec

    async def execute(self, tool: BaseEditTool, params: EditParams) -> ToolReturnValue:
        """Run the replace executor with exact uniqueness and atomic batches."""
        replace_edits: list[ReplaceEditItem] = []
        if params.edit is not None:
            if isinstance(params.edit, list):
                replace_edits = [
                    e if isinstance(e, ReplaceEditItem) else ReplaceEditItem.model_validate(e)
                    for e in params.edit
                ]
            elif isinstance(params.edit, ReplaceEditItem):
                replace_edits = [params.edit]
            else:
                replace_edits = [ReplaceEditItem.model_validate(params.edit)]
        file_path = params.file_path or ""
        if not file_path:
            return ToolError(
                message="File path cannot be empty.",
                brief="Empty file path",
            )
        replay = tool.idempotent_replay(params)
        if replay is not None:
            return replay

        try:
            p, cache_rel, path_error = tool.resolve_tool_path(file_path)
            if path_error is not None:
                return ToolError(message=path_error, brief="Invalid cache path")
            if p is None:
                return ToolError(message=f"File not found: {file_path}", brief="File not found")
            resolved_input = str(p) if tool.cache_only else file_path
            logical_path = p
            display_logical_path = tool.display_for(logical_path, cache_rel)
            rel_path = (
                display_logical_path
                if tool.cache_only
                else workspace_rel_path(logical_path, tool._work_dir)
            )
            _outside = False if tool.cache_only else not is_within_directory(
                logical_path.canonical(), tool._work_dir
            )
            err, _ = await tool._validate_path(p, resolved_input)
            if err:
                return err

            p = await tool._resolve_for_write(resolved_input)
            if not replace_edits:
                return ToolError(
                    message=f"No edits provided for {rel_path}.",
                    brief="No edits",
                )

            # Hold the canonical path lock across the whole read-modify-write
            # (reads, thread work, approval, snapshots, parse guards and
            # automatic repair) so concurrent edits serialize.
            async with keyed_locks(file_lock_keys(logical_path, p)):
                try:
                    st = await p.stat()
                    if not S_ISREG(st.st_mode):
                        return ToolError(
                            message=f"Path is a directory, not a file: {rel_path}",
                            brief="Invalid path",
                        )
                except FileNotFoundError:
                    return ToolError(
                        message=f"File not found: {rel_path}",
                        brief="File not found",
                    )

                content = await tool._read_text(p)
                original_content = content
                stale_err = tool.expected_version_error(
                    display_logical_path, content, params
                )
                if stale_err is not None:
                    return stale_err

                # Plan 24: register any existing conflict blocks so edit/history
                # ids match the ids surfaced by `read`.
                history = get_conflict_history(tool._session)
                original_blocks = scan_conflict_lines(
                    original_content.replace("\r\n", "\n").splitlines(), 1
                )
                for block in original_blocks:
                    history.register(
                        absolute_path=str(p),
                        display_path=display_logical_path,
                        block=block,
                    )
                # Plan 25: auto-generated guard (refused before edit work).
                if not params.allow_auto_generated:
                    gen_err = assert_editable_file_content(
                        content, display_logical_path, session=tool._session
                    )
                    if gen_err:
                        return gen_err
                with contextlib.suppress(Exception):
                    record_content_snapshot(
                        tool._session, str(p), content, seen_lines=None
                    )

                def _work() -> tuple[
                    str, int, int | None, str | None, str, int, list[str]
                ]:
                    """Apply items in order; abort on first structured failure."""
                    text = content
                    total = 0
                    fuzzy_notes: list[str] = []
                    for idx, item in enumerate(replace_edits, start=1):
                        nc, n, kind, note = self._apply_edit_detail(text, item)
                        if kind is not None or n == 0:
                            eff_kind = kind or "not_found"
                            occ = 0
                            if eff_kind == "ambiguous":
                                norm_old = self._normalize_line_endings(item.old)
                                occ = self._normalize_line_endings(text).count(norm_old)
                                mh = self._format_matches_hint(text, item.old)
                                hint_out = f"Matches:\n{mh}" if mh else ""
                            elif eff_kind == "not_found":
                                hint_out = self._not_found_hint(text, item.old, item.new)
                            else:
                                hint_out = ""
                            return text, total, idx, eff_kind, hint_out, occ, fuzzy_notes
                        text = nc
                        total += n
                        if note:
                            fuzzy_notes.append(note)
                    return text, total, None, None, "", 0, fuzzy_notes

                (
                    new_content,
                    total_replacements,
                    fail_idx,
                    fail_kind,
                    fail_hint_output,
                    fail_occurrences,
                    fuzzy_notes,
                ) = await asyncio.to_thread(_work)

                extra_notes: list[str] = []
                if fail_idx is not None and fail_kind == "not_found":
                    # Plan 25 M4: stale-anchor snapshot recovery when live file drifted.
                    recovery = None
                    if not is_last_tool_file_write(p, content):
                        recovery = await asyncio.to_thread(
                            self._try_snapshot_recovery,
                            tool._session,
                            str(p),
                            content,
                            replace_edits,
                        )
                    if recovery is not None:
                        new_content, total_replacements, rec_time = recovery
                        extra_notes.append(
                            "Note: file changed since read — applied against the "
                            f"version read at {rec_time}; re-read."
                        )
                        fail_idx = None

                if fail_idx is not None:
                    total_items = len(replace_edits)
                    if total_items == 1:
                        if fail_kind == "empty":
                            return ToolError(
                                message=(
                                    f"old_string must not be empty in {rel_path}. "
                                    "Use write to create or overwrite a file."
                                ),
                                brief="Empty old_string",
                            )
                        if fail_kind == "identical":
                            return ToolError(
                                message=(
                                    f"No changes to apply to {rel_path}: "
                                    "old_string and new_string are identical."
                                ),
                                brief="No changes to apply",
                            )
                        if fail_kind == "ambiguous":
                            return ToolError(
                                message=(
                                    f"Found {fail_occurrences} matches for old_string in {rel_path}, "
                                    "but expected exactly one. Add more surrounding context to make "
                                    "old_string unique, or set replace_all to true to replace every occurrence."
                                ),
                                output=fail_hint_output,
                                brief="Ambiguous match",
                            )
                        return ToolError(
                            message=(
                                f"Could not find old_string in {rel_path}. "
                                "It must match exactly, including whitespace and indentation."
                            ),
                            output=fail_hint_output,
                            brief="No replacements made",
                        )

                    # Multi-item batch: atomic abort, nothing written to disk.
                    reason_map = {
                        "not_found": "could not find old_string",
                        "ambiguous": "has multiple matches",
                        "empty": "has an empty old_string",
                        "identical": "has identical old_string and new_string",
                    }
                    reason = reason_map.get(fail_kind or "not_found", "failed")
                    return ToolError(
                        message=(
                            f"No replacements were made in {rel_path}: edit #{fail_idx} "
                            f"{reason}. 0 of {total_items} edits applied; file unchanged."
                        ),
                        output=fail_hint_output,
                        brief=(
                            "Ambiguous match"
                            if fail_kind == "ambiguous"
                            else "No replacements made"
                        ),
                    )

                # Base success line (spec template).
                plural = "s" if total_replacements != 1 else ""
                success_line = f"Edited {rel_path} ({total_replacements} replacement{plural})"

                for fn in fuzzy_notes:
                    if fn:
                        extra_notes.append(f"Note: {fn}")

                diff_blocks: list[DisplayBlock] = await build_diff_blocks(
                    str(logical_path), original_content, new_content
                )

                action = FileActions.EDIT if tool._is_within_workspace(p) else FileActions.EDIT_OUTSIDE
                approval_error = await tool.approve_write(
                    "edit",
                    action,
                    f"Edit file `{display_logical_path}`"
                    + (f" — {params.justification}" if params.justification else ""),
                    diff_blocks,
                )
                if approval_error is not None:
                    return approval_error

                file_path_str = str(logical_path)
                fmt_error, is_json = await tool._check_format(file_path_str, new_content)

                if is_json and fmt_error:
                    repaired = await tool._try_repair_json(new_content)
                    if repaired is not None:
                        new_content = repaired
                        fmt_error = None
                        diff_blocks = await build_diff_blocks(
                            str(logical_path), original_content, new_content
                        )

                conflict_err = await tool._check_conflicts(
                    display_logical_path, original_content, allow_conflicts=params.allow_conflicts
                )
                if conflict_err:
                    return conflict_err

                try:
                    if not tool._session.file_mtime.mark_dirty(str(p)):
                        extra_notes.append(
                            "Note: file changed since last read; snapshot recorded."
                        )
                except Exception:
                    pass

                post_write_info = await tool._write_text(
                    p, new_content, connect=getattr(params, "connect", True)
                )
                record_tool_file_write(p, new_content)
                new_content, fmt_note = await tool.apply_post_edit_formatter(
                    p, original_content, new_content
                )
                if tool.cache_only:
                    tool.record_cache_write(cache_rel)
                    extra_notes.append(tool.cache_note(cache_rel).strip())
                with contextlib.suppress(Exception):
                    record_content_snapshot(
                        tool._session, str(p), new_content, seen_lines=None
                    )
                with contextlib.suppress(Exception):
                    invalidate_fs_scan_after_write(str(p))
                try:
                    commit_warnings = tool.record_commit(
                        p,
                        display_logical_path,
                        original_content,
                        new_content,
                        params,
                        tool="edit",
                    )
                except Exception:
                    commit_warnings = []
                for warning in commit_warnings:
                    extra_notes.append(warning)
                if fmt_note:
                    extra_notes.append(fmt_note)

                # Plan 24: post-apply conflict bookkeeping.
                new_blocks = scan_conflict_lines(
                    new_content.replace("\r\n", "\n").splitlines(), 1
                )
                if original_blocks and not new_blocks:
                    history.invalidate_path(str(p))
                if len(new_blocks) > len(original_blocks):
                    introduced = len(new_blocks) - len(original_blocks)
                    lines_desc = ", ".join(
                        f"L{b.start_line}-{b.end_line}" for b in new_blocks
                    )
                    extra_notes.append(
                        f"Note: the edit introduced {introduced} conflict marker block(s)"
                        f" at {lines_desc}."
                    )

                guard = create_edit_parse_guard(
                    tool._session,
                    variant="replace",
                    arg=params.model_dump(),
                )
                await guard.observe_applied(str(logical_path), original_content, new_content)
                notes = await guard.finish(revert_on_failure=False)

                if fmt_error:
                    first_line = fmt_error.strip().splitlines()[0] if fmt_error.strip() else ""
                    extra_notes.append(
                        "Warning: format check reported an issue (file was written): "
                        + first_line
                    )

                for n_line in notes:
                    if n_line:
                        extra_notes.append(n_line)
                if post_write_info:
                    extra_notes.append(merge_message("", post_write_info))

                clean_notes = [s.strip() for s in extra_notes if s and s.strip()]
                final_output = success_line
                if clean_notes:
                    final_output += "\n" + "\n".join(clean_notes)

                return ToolOk(
                    output=final_output,
                    message="",
                    brief=f"Edited {rel_path}",
                )

        except (OSError, ValueError, RuntimeError) as e:
            logger.warning("edit failed: {path}: {error}", path=file_path, error=e)
            return ToolError(
                message=f"Failed to edit {rel_path if 'rel_path' in locals() else file_path}. Error: {e}",
                brief="Failed to edit file",
            )
        except MemoryError:
            raise
