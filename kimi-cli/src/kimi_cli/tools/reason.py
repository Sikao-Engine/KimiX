"""Tool call reason tracker.

Records why each tool was called by capturing the actual
``params.justification`` / ``params.reason`` text together with the tool name
(Phase 5: previously only the tool name was recorded).  When a
:class:`~kimi_cli.soul.working_state.WorkingStateStore` is active (or passed
explicitly), the reason is also written to the changed file's working-state
entry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from kosong.tooling import CallableTool2

_REASON_MAX_CHARS = 300


def _extract_reason(params: BaseModel) -> str:
    """Return the human-readable reason from validated tool params."""
    for attr in ("justification", "reason"):
        try:
            value = getattr(params, attr, None)
        except Exception:
            value = None
        if isinstance(value, str) and value.strip():
            return " ".join(value.strip().split())[:_REASON_MAX_CHARS]
    return ""


class ToolCallReason:
    """Tracks reasons for tool invocations.

    Each entry stores the tool name and the human-readable reason provided
    in the tool parameters, keyed by file path.
    """

    def __init__(self, working_state: Any | None = None) -> None:
        self._records: dict[str, list[str]] = {}
        self._reasons: dict[str, list[str]] = {}
        self._working_state = working_state

    def add_tool_call_reason(
        self,
        params: BaseModel,
        tool: CallableTool2[Any],
        *,
        working_state: Any | None = None,
    ) -> None:
        """Record a tool call for write or edit.

        Args:
            params: Validated parameters for the tool call. Expected to contain
                a ``file_path`` attribute of type ``str`` and optionally a
                ``justification`` or ``reason`` attribute.
            tool: The tool instance that was invoked. Must be write or edit.
            working_state: Optional WorkingStateStore to update the changed
                file's reason.  When omitted, the active working state (if
                any) is used.

        Raises:
            ValueError: If ``tool`` is not write or edit.
        """
        if tool.name not in ("write", "edit"):
            raise ValueError(f"Expected write or edit, got {tool.name}")
        raw_path: str = getattr(params, "file_path", "")
        if not raw_path:
            raise ValueError("params must contain a non-empty 'file_path' attribute.")
        path: str = str(Path(raw_path).resolve())
        reason = _extract_reason(params)
        self._records.setdefault(path, []).append(tool.name)
        self._reasons.setdefault(path, []).append(reason)
        if reason:
            store = working_state
            if store is None:
                store = getattr(self, "_working_state", None)
            if store is None:
                try:
                    from kimi_cli.soul.working_state import get_active_working_state

                    store = get_active_working_state()
                except Exception:  # noqa: BLE001
                    store = None
            setter = getattr(store, "set_file_reason", None)
            if callable(setter):
                try:
                    setter(raw_path, reason)
                except Exception:  # noqa: BLE001 — bookkeeping must never break a tool
                    pass

    def reasons_for(self, path: str) -> list[str]:
        """Return all recorded reasons for *path* (aligned with ``_records``)."""
        abs_path = str(Path(path).resolve())
        return list(self._reasons.get(abs_path, []))

    def last_reason(self, path: str) -> str:
        """Return the most recent non-empty reason recorded for *path*."""
        for reason in reversed(self.reasons_for(path)):
            if reason:
                return reason
        return ""

    @staticmethod
    def _render_reason_suffix(reasons: list[str] | None) -> str:
        if not reasons:
            return ""
        last = ""
        for reason in reversed(reasons):
            if reason:
                last = reason
                break
        return f" — {last}" if last else ""

    def formatted_print(self, paths: list[str]) -> str:
        """Find the paths' changes and return them as a formatted string.

        Args:
            paths: The file paths to look up. Each will be resolved to an absolute path.

        Returns:
            A formatted string containing all changes for the given paths.
        """
        lines: list[str] = []
        for path in paths:
            abs_path = str(Path(path).resolve())
            records = self._records.get(abs_path)
            if not records:
                lines.append(f"- {abs_path}: no record")
                continue

            suffix = self._render_reason_suffix(self._reasons.get(abs_path))
            lines.append(f"- {abs_path} ({', '.join(records)}){suffix}")

        return "\n".join(lines)

    @property
    def reasons(self) -> dict[str, list[str]]:
        """Copy of the recorded reason lists keyed by absolute file path."""
        return {path: list(items) for path, items in self._reasons.items()}

    @property
    def changed_files(self) -> list[str]:
        """Return a sorted list of absolute paths that have been recorded."""
        return sorted(self._records.keys())

    def to_markdown(self, cwd: Path | None = None, max_count: int = 100) -> str:
        """Return a dense markdown representation of changed files.

        Args:
            cwd: Optional directory to make paths relative to.
            max_count: Maximum number of records to show per file. Defaults to 100.
        """
        if not self._records:
            return ""
        lines = ["Changed files:"]
        target_paths = sorted(self._records.keys())
        for path in target_paths:
            records = self._records.get(path)
            if not records:
                continue
            display_path = path
            if cwd is not None:
                try:
                    display_path = str(Path(path).relative_to(cwd.resolve()))
                except ValueError:
                    display_path = path
            shown = records[-max_count:] if max_count > 0 else []
            joined = ", ".join(shown)
            suffix = self._render_reason_suffix(self._reasons.get(path))
            lines.append(f"- {display_path} ({joined}){suffix}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Remove all recorded reasons."""
        self._records.clear()
        self._reasons.clear()

    def __len__(self) -> int:
        return sum(len(records) for records in self._records.values())

    def __bool__(self) -> bool:
        return bool(self._records)
