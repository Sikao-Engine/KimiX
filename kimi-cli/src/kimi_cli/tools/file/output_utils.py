"""Pure, dependency-free helpers for taming Grep/Glob tool output.

These helpers are intentionally standalone: they never touch a Runtime, the
filesystem, or any third-party library, so they can be unit-tested in
isolation and reused by any tool that emits line-based output.

Three problems they solve:

1. **Folding** — head+tail fold of long line lists instead of blind tail
   dropping, so both the beginning and the end of a result set stay visible
   with an explicit ``… (N lines omitted) …`` marker.
2. **Dedup** — collapse long runs of identical lines into
   ``first-occurrence  (N repeats)``, matching rtk's dedup style so behavior
   is consistent whether the external rtk binary or this local fallback ran.
3. **rtk protocol cleanup** — strip rtk's wrapper header and fold markers out
   of the line stream (they are not real result lines) and surface their
   content as structured metadata instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import regex as re

#: Default fold budget applied by :func:`fold_lines`.
DEFAULT_MAX_LINES = 200

#: Lines shorter than this are never worth folding; also the default per-line
#: hard cap used by :func:`truncate_line`.
DEFAULT_MAX_LINE_LEN = 500

#: Context-window baseline (tokens) at which unscaled built-in output limits apply.
TOOL_CONTEXT_BASELINE_TOKENS = 100_000


def context_limit_factor(
    max_context_size: int | None,
    *,
    min_factor: float = 0.25,
    max_factor: float = 16.0,
) -> float:
    """Return a context-window scaling factor clamped to ``[min_factor, max_factor]``.

    Returns ``1.0`` (unscaled baseline limit) when the model context size is
    unknown or non-positive. Unlike a hard-coded ceiling, a larger model
    context window yields a proportionally larger output limit.
    """
    if (
        not isinstance(max_context_size, int)
        or isinstance(max_context_size, bool)
        or max_context_size <= 0
    ):
        return 1.0
    factor = max_context_size / TOOL_CONTEXT_BASELINE_TOKENS
    return min(max(factor, min_factor), max_factor)


def scaled_output_limit(
    base: int,
    max_context_size: int | None,
    *,
    min_factor: float = 0.25,
    max_factor: float = 16.0,
) -> int:
    """Scale a baseline output limit (bytes or chars) by model context size."""
    factor = context_limit_factor(
        max_context_size, min_factor=min_factor, max_factor=max_factor
    )
    return max(1, int(base * factor))


def resolve_max_context_size(source: Any) -> int | None:
    """Best-effort extraction of ``max_context_size`` from a Runtime, LLM, or Session.

    Pure duck-typing helper (no Runtime/Session import) returning ``None`` when
    no positive integer context size can be found.
    """
    if source is None:
        return None
    candidates: list[Any] = []
    if isinstance(source, int) and not isinstance(source, bool):
        candidates.append(source)
    candidates.append(getattr(source, "max_context_size", None))
    llm = getattr(source, "llm", None)
    candidates.append(getattr(llm, "max_context_size", None))
    custom_config = getattr(source, "custom_config", None)
    if isinstance(custom_config, dict):
        candidates.append(custom_config.get("max_context_size"))
        provider_dict = custom_config.get("provider_dict")
        if isinstance(provider_dict, dict):
            candidates.append(provider_dict.get("max_context_size"))
        config_json = custom_config.get("config_json")
        if isinstance(config_json, dict):
            candidates.append(config_json.get("max_context_size"))
            model_cfg = config_json.get("model")
            if isinstance(model_cfg, dict):
                candidates.append(model_cfg.get("max_context_size"))
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    return None

#: rtk protocol: ``42 matches in 3 files:`` at the top of the output.
_RTK_HEADER_RE = re.compile(r"^(\d+) matches in (\d+) files:$")

#: rtk protocol: per-file fold marker, e.g.
#: ``  +37 more in C:\path\file.py [see remaining: tail -n +26 <log>]``
_RTK_PER_FILE_FOLD_RE = re.compile(
    r"^\s*\+(\d+) more in (.+?) \[see remaining: (.*)\]$"
)

#: rtk protocol: files fold marker, e.g.
#: ``+133 more files [see remaining: tail -n +300 <log>]``
_RTK_FILES_FOLD_RE = re.compile(r"^\s*\+(\d+) more files \[see remaining: (.*)\]$")

#: Inside ``[see remaining: ...]`` rtk emits a tail hint like
#: ``tail -n +26 <log-path>``; parse it into (start_line, log_path).
_RTK_TAIL_HINT_RE = re.compile(r"^tail -n \+(\d+)\s+(\S+)$")

#: The dedup suffix appended by :func:`dedup_lines` (rtk-compatible style).
_REPEATS_SUFFIX_RE = re.compile(r"\s+\(\d+ repeats\)$")


def fold_lines(
    lines: list[str],
    max_lines: int = DEFAULT_MAX_LINES,
    *,
    head: int | None = None,
    tail: int | None = None,
) -> tuple[list[str], int]:
    """Fold *lines* to at most *max_lines* using a head+tail fold.

    When ``len(lines) <= max_lines`` the list is returned unchanged with an
    omitted count of ``0``.  Otherwise the first ``head`` lines and the last
    ``tail`` lines are kept (``head = max(1, max_lines // 2)``,
    ``tail = max_lines - head`` by default) with the marker line
    ``… (N lines omitted) …`` inserted between them.

    A *max_lines* of ``0`` or negative means "unlimited": the list is
    returned unchanged.  Empty and whitespace-only lines are preserved
    verbatim — callers decide whether to strip them.

    Returns:
        ``(folded_lines, omitted_count)``.
    """
    if max_lines <= 0 or len(lines) <= max_lines:
        return lines, 0

    head_count = max(1, max_lines // 2) if head is None else max(0, head)
    tail_count = max_lines - head_count if tail is None else max(0, tail)
    if head_count + tail_count > max_lines:
        # Keep the caller-specified head, cap the tail to the budget.
        tail_count = max(0, max_lines - head_count)

    omitted = len(lines) - (head_count + tail_count)
    if omitted <= 0:
        return lines, 0

    marker = f"… ({omitted} lines omitted) …"
    folded = lines[:head_count] + [marker] + lines[len(lines) - tail_count:]
    return folded, omitted


@dataclass(frozen=True, slots=True)
class FoldPreview:
    """Head+tail preview and original size counters from :func:`fold_text_preview`."""

    text: str
    original_chars: int
    original_lines: int
    head_chars: int
    tail_chars: int
    truncated: bool


_DEFAULT_TEXT_PREVIEW_MARKER = (
    "\n… ({omitted_chars} chars / {omitted_lines} lines omitted; "
    "showing first {kept_head} + last {kept_tail} of {original_chars} chars, "
    "{original_lines} lines) …\n"
)


def _text_line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + 1


def _render_preview_marker(
    template: str | None,
    *,
    omitted_chars: int,
    omitted_lines: int,
    kept_head: int,
    kept_tail: int,
    original_chars: int,
    original_lines: int,
) -> str:
    fields = {
        "omitted_chars": omitted_chars,
        "omitted_lines": omitted_lines,
        "kept_head": kept_head,
        "kept_tail": kept_tail,
        "original_chars": original_chars,
        "original_lines": original_lines,
    }
    if template is not None:
        try:
            return template.format(**fields)
        except Exception:  # noqa: BLE001 - malformed custom template falls back
            pass
    return _DEFAULT_TEXT_PREVIEW_MARKER.format(**fields)


def _align_head_cut(text: str, cut: int) -> int:
    """Pull a head cut back to the nearest newline when that keeps >= half."""
    if cut <= 0:
        return 0
    newline = text.rfind("\n", 0, cut)
    if newline >= max(1, cut // 2):
        return newline
    return cut


def _align_tail_chars(text: str, tail_chars: int) -> int:
    """Shrink a tail slice so it starts at a line boundary when close."""
    if tail_chars <= 0:
        return 0
    start = len(text) - tail_chars
    newline = text.find("\n", start)
    if newline != -1 and newline + 1 <= start + tail_chars // 2:
        return len(text) - (newline + 1)
    return tail_chars


def fold_text_preview(
    text: str,
    max_chars: int,
    *,
    head_ratio: float = 0.5,
    marker_template: str | None = None,
) -> FoldPreview:
    """Return a head+tail preview bounded to *max_chars* with an omitted-count marker.

    Text that already fits (or a non-positive budget) is returned unchanged with
    ``truncated=False``. Cuts prefer nearby newline boundaries; tiny budgets fall
    back to a short marker or a plain head cut.
    """
    original_chars = len(text)
    original_lines = _text_line_count(text)
    if max_chars <= 0 or original_chars <= max_chars:
        return FoldPreview(
            text=text,
            original_chars=original_chars,
            original_lines=original_lines,
            head_chars=original_chars,
            tail_chars=0,
            truncated=False,
        )

    ratio = min(0.9, max(0.1, head_ratio))
    available = max_chars
    head_chars = 0
    tail_chars = 0
    result = text[:max_chars]

    for _ in range(8):
        head_budget = max(0, int(available * ratio))
        tail_budget = max(0, available - head_budget)
        head_chars = _align_head_cut(text, head_budget)
        tail_chars = _align_tail_chars(text, tail_budget)
        if head_chars + tail_chars >= original_chars:
            tail_chars = max(0, original_chars - head_chars - 1)
        omitted_chars = original_chars - head_chars - tail_chars
        omitted_text = text[head_chars : original_chars - tail_chars if tail_chars else original_chars]
        omitted_lines = _text_line_count(omitted_text)
        marker = _render_preview_marker(
            marker_template,
            omitted_chars=omitted_chars,
            omitted_lines=omitted_lines,
            kept_head=head_chars,
            kept_tail=tail_chars,
            original_chars=original_chars,
            original_lines=original_lines,
        )
        head_text = text[:head_chars]
        tail_text = text[original_chars - tail_chars :] if tail_chars else ""
        result = head_text + marker + tail_text
        if len(result) <= max_chars:
            break
        excess = len(result) - max_chars
        next_available = max(0, available - excess - 1)
        if next_available == available:
            next_available = max(0, available - 16)
        available = next_available
        if available <= 0:
            break

    if len(result) <= max_chars:
        return FoldPreview(
            text=result,
            original_chars=original_chars,
            original_lines=original_lines,
            head_chars=head_chars,
            tail_chars=tail_chars,
            truncated=True,
        )

    # Tiny-budget fallback: try a short marker, then a plain head cut.
    omitted_chars = original_chars - head_chars - tail_chars
    short_marker = f"… ({omitted_chars} chars omitted) …"
    if len(short_marker) + 4 <= max_chars:
        head_chars = min(original_chars - 1, max_chars - len(short_marker) - 1)
        result = text[:head_chars] + "\n" + short_marker
        return FoldPreview(
            text=result,
            original_chars=original_chars,
            original_lines=original_lines,
            head_chars=head_chars,
            tail_chars=0,
            truncated=True,
        )
    head_chars = max_chars
    return FoldPreview(
        text=text[:max_chars],
        original_chars=original_chars,
        original_lines=original_lines,
        head_chars=head_chars,
        tail_chars=0,
        truncated=True,
    )


def dedup_lines(
    lines: list[str],
    *,
    min_repeats: int = 3,
) -> tuple[list[str], int]:
    """Collapse runs of ≥ *min_repeats* identical lines into one + count.

    A run of ``k`` identical consecutive lines (``k >= min_repeats``) becomes
    a single line of the form ``first-occurrence  (k-1 repeats)`` — the same
    marker style rtk uses, so results look consistent whether the external
    rtk binary or this local fallback performed the dedup.

    Returns:
        ``(collapsed_lines, saved_count)`` where *saved_count* is the number
        of lines removed from the input.
    """
    if min_repeats < 2:
        min_repeats = 2
    if len(lines) < 2:
        return lines, 0

    out: list[str] = []
    saved = 0
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        j = i + 1
        while j < n and lines[j] == line:
            j += 1
        run_len = j - i
        if run_len >= min_repeats:
            out.append(f"{line}  ({run_len - 1} repeats)")
            saved += run_len - 1
        else:
            out.extend(lines[i:j])
        i = j
    return out, saved


def truncate_line(line: str, max_len: int = DEFAULT_MAX_LINE_LEN) -> str:
    """Hard-cut *line* to at most *max_len* chars with a ``… [+K chars]`` marker.

    The marker reports how many characters were removed so the model can
    estimate how much information was dropped.  When *max_len* is too small
    to fit the marker the line is cut at *max_len* without a marker.

    Returns:
        The possibly-truncated line.
    """
    if len(line) <= max_len:
        return line

    marker = f"… [+{len(line) - max_len} chars]"
    if len(marker) >= max_len:
        return line[:max_len]
    return line[: max_len - len(marker)] + marker


def _parse_tail_hint(content: str) -> dict[str, Any]:
    """Parse the ``[see remaining: ...]`` payload into metadata fields."""
    m = _RTK_TAIL_HINT_RE.match(content.strip())
    if m:
        return {"start_line": int(m.group(1)), "log": m.group(2)}
    return {"start_line": None, "log": content.strip() or None}


def parse_rtk_rg_output(lines: list[str]) -> tuple[list[str], dict[str, Any]]:
    """Remove rtk protocol lines and return cleaned lines + metadata.

    rtk wraps ``rg`` and injects protocol lines into the output stream:

    - a header ``42 matches in 3 files:`` (content mode) followed by a blank
      line;
    - per-file fold markers ``  +37 more in <path> [see remaining: ...]``;
    - a files fold marker ``+133 more files [see remaining: ...]``.

    These are not real result lines: they pollute the line stream, confuse
    path filters and pagination counters, and leak into the model context.
    This function strips them and returns the remaining lines untouched (the
    order and content of real lines is preserved, including separators and
    blank lines) plus structured metadata.

    Plain rg output (no rtk protocol lines) passes through untouched with an
    empty metadata dict.

    Args:
        lines: Split output lines (no trailing newline).

    Returns:
        ``(cleaned_lines, metadata)`` where *metadata* contains:
        ``total_matches``, ``total_files`` (from the header),
        ``folded_files`` — a list of ``{path, count, log, start_line}`` for
        each per-file fold marker, and ``skipped_files`` / ``skipped_log``
        for the files fold marker.
    """
    metadata: dict[str, Any] = {
        "total_matches": None,
        "total_files": None,
        "folded_files": [],
        "skipped_files": None,
        "skipped_log": None,
    }

    cleaned: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]

        header = _RTK_HEADER_RE.match(line)
        if header:
            metadata["total_matches"] = int(header.group(1))
            metadata["total_files"] = int(header.group(2))
            # Header is followed by a blank separator line — drop it too.
            if i + 1 < n and not lines[i + 1].strip():
                i += 1
            i += 1
            continue

        per_file = _RTK_PER_FILE_FOLD_RE.match(line)
        if per_file:
            hint = _parse_tail_hint(per_file.group(3))
            metadata["folded_files"].append(
                {
                    "path": per_file.group(2),
                    "count": int(per_file.group(1)),
                    "log": hint["log"],
                    "start_line": hint["start_line"],
                }
            )
            i += 1
            continue

        files_fold = _RTK_FILES_FOLD_RE.match(line)
        if files_fold:
            metadata["skipped_files"] = int(files_fold.group(1))
            hint = _parse_tail_hint(files_fold.group(2))
            metadata["skipped_log"] = hint["log"]
            i += 1
            continue

        cleaned.append(line)
        i += 1

    return cleaned, metadata
