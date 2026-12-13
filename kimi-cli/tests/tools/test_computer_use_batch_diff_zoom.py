"""Tests for Feature 6C: computer_use batch, accessibility semantic diffs, and zoom."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import orjson
from kosong.tooling import ToolOk
from PIL import Image

from kimi_cli.tools.computer_use import ComputerBatchStep, ComputerUse, Params
from kimi_cli.tools.computer_use.diff import (
    ElementSnapshot,
    compute_semantic_diff,
)
from kimi_cli.tools.computer_use.windows import (
    ActionResult,
    CaptureResult,
    ComputerBackendError,
    UIElement,
    WindowsComputerBackend,
)


def _ui(
    idx: int,
    role: str,
    label: str,
    bounds: tuple[int, int, int, int],
    *,
    value: str | None = None,
    checked: bool | None = None,
    selected: bool | None = None,
) -> UIElement:
    ctrl = MagicMock()
    ctrl.is_visible.return_value = True
    return UIElement(
        index=idx,
        role=role,
        label=label,
        bounds=bounds,
        pid=100,
        window_id=999,
        control=ctrl,
        value=value,
        checked=checked,
        selected=selected,
    )


def test_semantic_diff_handles_adds_removes_changes_reordering_and_char_savings() -> None:
    prev = [
        ElementSnapshot(i, "Button", f"Action {i}", (10, i * 30, 80, 24))
        for i in range(1, 41)
    ] + [
        ElementSnapshot(41, "CheckBox", "Remember me", (10, 1300, 120, 24), checked=False),
        ElementSnapshot(42, "Button", "Loading...", (10, 1340, 80, 24)),
    ]
    # Reorder first two buttons slightly (should remain unchanged, not false add/remove!)
    curr = [
        ElementSnapshot(1, "Button", "Action 2", (10, 62, 80, 24)),
        ElementSnapshot(2, "Button", "Action 1", (10, 31, 80, 24)),
    ] + [
        ElementSnapshot(i, "Button", f"Action {i}", (10, i * 30, 80, 24))
        for i in range(3, 41)
    ] + [
        ElementSnapshot(41, "CheckBox", "Remember me", (10, 1300, 120, 24), checked=True),
        ElementSnapshot(42, "Edit", "User ID", (10, 1340, 150, 24), value="alice"),
    ]

    diff = compute_semantic_diff(prev, curr)
    assert len(diff.added) == 1
    assert '+ e42 Edit "User ID" [value="alice"]' in diff.added[0]
    assert len(diff.removed) == 1
    assert '- e42 Button "Loading..."' in diff.removed[0]
    assert len(diff.changed) == 1
    assert 'CheckBox "Remember me": checked false -> true' in diff.changed[0]
    assert diff.unchanged_count == 40
    assert "unchanged: 40 elements" in diff.text

    # Verify >=60% reduction compared to full capture JSON
    full_capture_json = orjson.dumps(
        [{"element": e.index, "role": e.role, "label": e.label, "bounds": list(e.bounds)} for e in curr]
    ).decode()
    assert len(diff.text) < len(full_capture_json) * 0.30


async def test_computer_use_post_action_semantic_diff_and_batch_stop_on_failure(
    tmp_path: Path,
) -> None:
    approval = MagicMock()
    approval.request = AsyncMock(return_value=SimpleNamespace(__bool__=lambda s: True))
    runtime = SimpleNamespace(llm=None)
    session = SimpleNamespace(dir=tmp_path)

    el_before = [
        _ui(1, "CheckBox", "Agree", (10, 10, 80, 20), checked=False),
        _ui(2, "Button", "Next", (10, 50, 80, 24)),
    ]
    el_after = [
        _ui(1, "CheckBox", "Agree", (10, 10, 80, 20), checked=True),
        _ui(2, "Button", "Next", (10, 50, 80, 24)),
    ]

    backend = MagicMock()
    backend.capture.return_value = CaptureResult(
        snapshot_id="snap-1",
        mode="ax",
        width=800,
        height=600,
        app="app.exe",
        window_title="Demo",
        window_id=999,
        pid=100,
        origin=(0, 0),
        png_data=None,
        elements=el_before,
    )
    backend.capture_current.return_value = CaptureResult(
        snapshot_id="snap-2",
        mode="ax",
        width=800,
        height=600,
        app="app.exe",
        window_title="Demo",
        window_id=999,
        pid=100,
        origin=(0, 0),
        png_data=None,
        elements=el_after,
    )
    backend.click.return_value = ActionResult("click", "clicked", "uia_toggle", verified=True, effect="confirmed")

    tool = ComputerUse(runtime, approval, session, backend=backend)  # type: ignore[arg-type]

    # 1. Capture baseline
    cap = await tool(Params(action="capture", mode="ax"))
    assert isinstance(cap, ToolOk)

    # 2. Single action returns semantic diff + fresh snapshot_id automatically
    act = await tool(Params(action="click", element=1, snapshot_id="snap-1"))
    assert isinstance(act, ToolOk)
    payload = orjson.loads(act.output)
    assert payload["snapshot_id"] == "snap-2"
    assert payload["semantic_diff"]["changed"] == 1
    assert "checked false -> true" in payload["semantic_diff"]["text"]

    # 3. Batch executes sequentially and stops immediately on first error
    backend.set_value.side_effect = ComputerBackendError("read-only field", "set_value_failed")
    batch_res = await tool(
        Params(
            action="batch",
            steps=[
                ComputerBatchStep(action="click", element=1),
                ComputerBatchStep(action="set_value", element=2, value="abc"),
                ComputerBatchStep(action="click", element=2),  # must NOT run
            ],
        )
    )
    assert isinstance(batch_res, ToolOk)
    bdata = orjson.loads(batch_res.output)
    assert bdata["ok"] is False
    assert bdata["completed_steps"] == 1
    assert bdata["total_steps"] == 3
    assert bdata["failed_step"]["step"] == 2
    assert bdata["failed_step"]["code"] == "set_value_failed"
    # Upfront approval requested once for the whole batch
    assert approval.request.call_args.args[1] == "computer_use:batch:background"


def test_computer_use_zoom_crop_enlarge_and_exact_coordinate_remapping() -> None:
    backend = WindowsComputerBackend.__new__(WindowsComputerBackend)
    backend.max_elements = 200
    backend._target = None
    backend._capture_origin = (100, 200)
    backend._capture_size = (400, 300)
    backend._snapshot_id = "orig-snap"
    backend._zoom_transform = None
    backend._last_raw_image = Image.new("RGB", (400, 300), (20, 30, 40))
    el5 = _ui(5, "Button", "Tiny OK", (150, 260, 40, 20))  # relative to origin (100,200) => (50, 60, 40, 20)
    backend._elements = [el5]

    zoomed = backend.zoom(region=(40, 50, 100, 80), zoom_scale=2.0, snapshot_id="orig-snap")
    assert zoomed.width == 200
    assert zoomed.height == 160
    assert zoomed.png_data is not None
    assert zoomed.zoom_info == {
        "crop_x": 40,
        "crop_y": 50,
        "crop_width": 100,
        "crop_height": 80,
        "scale": 2.0,
    }
    # Window-level element index 5 is preserved in zoomed overlay
    assert [e.index for e in zoomed.elements] == [5]

    # Clicking zoomed pixel (60, 40) -> window offset (40 + 30, 50 + 20) = (70, 70) -> screen (170, 270)
    abs_pt = backend._absolute_coordinate((60, 40), snapshot_id=zoomed.snapshot_id)
    assert abs_pt == (170, 270)
