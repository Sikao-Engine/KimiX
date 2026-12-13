"""Accessibility-tree semantic diffing for ``computer_use`` post-action observations."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ElementSnapshot:
    """Compact semantic snapshot of one UI Automation element."""

    index: int
    role: str
    label: str
    bounds: tuple[int, int, int, int]
    value: str | None = None
    checked: bool | None = None
    selected: bool | None = None
    expanded: bool | None = None
    enabled: bool = True

    def format_line(self, prefix: str = "") -> str:
        label = self.label.replace("\n", " ").strip()
        if len(label) > 100:
            label = label[:97] + "..."
        attrs: list[str] = []
        if self.value is not None and self.value != "":
            clipped = self.value if len(self.value) <= 60 else self.value[:57] + "..."
            attrs.append(f'value="{clipped}"')
        if self.checked is not None:
            attrs.append("checked" if self.checked else "unchecked")
        if self.selected is True:
            attrs.append("selected")
        if self.expanded is not None:
            attrs.append(f"expanded={'true' if self.expanded else 'false'}")
        if not self.enabled:
            attrs.append("disabled")
        label_part = f' "{label}"' if label else ""
        attr_part = f" [{', '.join(attrs)}]" if attrs else ""
        lead = f"{prefix} " if prefix else ""
        return f"{lead}e{self.index} {self.role}{label_part}{attr_part}"


@dataclass(frozen=True, slots=True)
class SemanticDiff:
    added: tuple[str, ...]
    removed: tuple[str, ...]
    changed: tuple[str, ...]
    unchanged_count: int
    total_elements: int
    truncated: bool
    remaining: int
    text: str

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "added": len(self.added),
            "removed": len(self.removed),
            "changed": len(self.changed),
            "unchanged": self.unchanged_count,
            "total_elements": self.total_elements,
            "text": self.text,
        }
        if self.truncated:
            payload["truncated"] = True
            payload["remaining"] = self.remaining
        return payload


def snapshot_from_ui_elements(elements: Sequence[Any]) -> list[ElementSnapshot]:
    """Convert backend ``UIElement`` objects into immutable ``ElementSnapshot`` records."""
    snaps: list[ElementSnapshot] = []
    for el in elements:
        bounds = getattr(el, "bounds", (0, 0, 0, 0))
        if not isinstance(bounds, tuple) or len(bounds) != 4:
            bounds = tuple(bounds) if len(bounds) == 4 else (0, 0, 0, 0)
        snaps.append(
            ElementSnapshot(
                index=int(getattr(el, "index", len(snaps) + 1)),
                role=str(getattr(el, "role", "Custom")),
                label=str(getattr(el, "label", "")),
                bounds=(int(bounds[0]), int(bounds[1]), int(bounds[2]), int(bounds[3])),
                value=getattr(el, "value", None),
                checked=getattr(el, "checked", None),
                selected=getattr(el, "selected", None),
                expanded=getattr(el, "expanded", None),
                enabled=bool(getattr(el, "enabled", True)),
            )
        )
    return snaps


def _center_dist_sq(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay = a[0] + a[2] * 0.5, a[1] + a[3] * 0.5
    bx, by = b[0] + b[2] * 0.5, b[1] + b[3] * 0.5
    return (ax - bx) ** 2 + (ay - by) ** 2


def _state_changes(prev: ElementSnapshot, curr: ElementSnapshot) -> list[str]:
    diffs: list[str] = []
    if prev.value != curr.value:
        diffs.append(f"value {prev.value!r} -> {curr.value!r}")
    if prev.checked != curr.checked:
        diffs.append(f"checked {str(prev.checked).lower()} -> {str(curr.checked).lower()}")
    if prev.selected != curr.selected:
        diffs.append(f"selected {str(prev.selected).lower()} -> {str(curr.selected).lower()}")
    if prev.expanded != curr.expanded:
        diffs.append(f"expanded {str(prev.expanded).lower()} -> {str(curr.expanded).lower()}")
    if prev.enabled != curr.enabled:
        diffs.append(f"enabled {str(prev.enabled).lower()} -> {str(curr.enabled).lower()}")
    return diffs


def compute_semantic_diff(
    prev: Sequence[ElementSnapshot],
    curr: Sequence[ElementSnapshot],
    *,
    max_lines: int = 40,
) -> SemanticDiff:
    """Compute a compact accessibility-tree semantic diff between *prev* and *curr*.

    Pairs elements by ``(role, label)`` with nearest spatial proximity tie-breaking
    so minor reordering or shifts do not trigger spurious add/remove churn.
    """
    prev_buckets: dict[tuple[str, str], list[int]] = {}
    for i, el in enumerate(prev):
        prev_buckets.setdefault((el.role, el.label), []).append(i)

    curr_buckets: dict[tuple[str, str], list[int]] = {}
    for j, el in enumerate(curr):
        curr_buckets.setdefault((el.role, el.label), []).append(j)

    matched_prev: set[int] = set()
    matched_curr: set[int] = set()
    changed_lines: list[str] = []
    unchanged_count = 0

    for key, curr_indices in curr_buckets.items():
        prev_indices = prev_buckets.get(key)
        if not prev_indices:
            continue
        remaining_prev = list(prev_indices)
        for j in curr_indices:
            if not remaining_prev:
                break
            c_el = curr[j]
            # Choose spatially closest unmatched previous element with same (role, label)
            best_pos = min(
                range(len(remaining_prev)),
                key=lambda pos: _center_dist_sq(prev[remaining_prev[pos]].bounds, c_el.bounds),
            )
            i = remaining_prev.pop(best_pos)
            p_el = prev[i]
            matched_prev.add(i)
            matched_curr.add(j)
            deltas = _state_changes(p_el, c_el)
            if deltas:
                label_part = f' "{c_el.label[:80]}"' if c_el.label else ""
                changed_lines.append(f"~ e{c_el.index} {c_el.role}{label_part}: {', '.join(deltas)}")
            else:
                unchanged_count += 1

    added_lines = [
        curr[j].format_line("+") for j in range(len(curr)) if j not in matched_curr
    ]
    removed_lines = [
        prev[i].format_line("-") for i in range(len(prev)) if i not in matched_prev
    ]

    all_diff_lines = added_lines + changed_lines + removed_lines
    truncated = len(all_diff_lines) > max_lines
    remaining = max(0, len(all_diff_lines) - max_lines)
    shown_lines = all_diff_lines[:max_lines]
    if not shown_lines:
        shown_lines.append("(no semantic changes)")
    summary_line = f"unchanged: {unchanged_count} elements"
    if truncated:
        summary_line += f" (truncated: true, remaining: {remaining})"
    shown_lines.append(summary_line)

    return SemanticDiff(
        added=tuple(added_lines),
        removed=tuple(removed_lines),
        changed=tuple(changed_lines),
        unchanged_count=unchanged_count,
        total_elements=len(curr),
        truncated=truncated,
        remaining=remaining,
        text="\n".join(shown_lines),
    )


def render_compact_elements(
    elements: Sequence[ElementSnapshot], *, max_lines: int = 60
) -> str:
    """Compact fallback listing when the target window changed or has no baseline."""
    lines = [el.format_line() for el in elements[:max_lines]]
    if len(elements) > max_lines:
        lines.append(f"... (truncated: true, remaining: {len(elements) - max_lines})")
    return "\n".join(lines)
