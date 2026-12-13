"""Tests for Feature 6A/6B: Compact browser DOM lines, e1 refs, and AST-sandboxed run_script."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import orjson
import pytest
from kosong.tooling import ToolError, ToolOk

from kimi_cli.tools.browser_use import BrowserUse, Params
from kimi_cli.tools.browser_use.backend import render_compact_snapshot
from kimi_cli.tools.browser_use.policy import BrowserPolicyError
from kimi_cli.tools.browser_use.script_runner import (
    BrowserScriptError,
    run_browser_script,
    validate_browser_script_ast,
)


def test_element_ref_parsing_accepts_e_prefix_and_integers() -> None:
    p1 = Params(action="click", element="e12")  # type: ignore[arg-type]
    assert p1.element == 12
    p2 = Params(action="click", element="E7")  # type: ignore[arg-type]
    assert p2.element == 7
    p3 = Params(action="click", element=3)
    assert p3.element == 3


def test_compact_snapshot_format_and_75pct_char_reduction() -> None:
    elements = [
        {
            "element": 1,
            "tag": "input",
            "role": "checkbox",
            "label": "Select user37",
            "value": None,
            "name": "sel_37",
            "input_type": "checkbox",
            "checked": True,
            "bounds": [12, 48, 18, 18],
        },
        {
            "element": 2,
            "tag": "a",
            "role": "link",
            "label": "user37",
            "value": None,
            "name": None,
            "input_type": None,
            "checked": None,
            "href": "/users/37",
            "bounds": [40, 48, 120, 20],
        },
        {
            "element": 3,
            "tag": "input",
            "role": "email",
            "label": "Email",
            "value": "a@b.com",
            "name": "email",
            "input_type": "email",
            "checked": None,
            "required": True,
            "bounds": [40, 80, 220, 32],
        },
        {
            "element": 4,
            "tag": "button",
            "role": "button",
            "label": "More options",
            "value": None,
            "name": None,
            "input_type": None,
            "checked": None,
            "expanded": False,
            "bounds": [280, 80, 100, 32],
        },
        {
            "element": 5,
            "tag": "button",
            "role": "button",
            "label": "Submit",
            "value": None,
            "name": None,
            "input_type": None,
            "checked": None,
            "disabled": True,
            "bounds": [40, 130, 90, 32],
        },
    ] * 10
    for i, el in enumerate(elements, start=1):
        elements[i - 1] = {**el, "element": i}

    compact = render_compact_snapshot(
        elements=elements,
        url="https://example.com/users",
        title="Users",
        tab=1,
        tab_count=2,
        element_total=138,
        snapshot_id="snap123",
    )
    legacy_json = orjson.dumps(
        {
            "ok": True,
            "action": "snapshot",
            "url": "https://example.com/users",
            "title": "Users",
            "tab": 1,
            "tab_count": 2,
            "snapshot_id": "snap123",
            "elements": elements,
            "element_count": len(elements),
            "element_total": 138,
            "truncated": True,
            "coordinate_system": "Bounds are CSS pixels relative to the page viewport.",
        },
        option=orjson.OPT_INDENT_2,
    ).decode("utf-8")

    assert 'e1 checkbox "Select user37" [checked]' in compact
    assert 'e2 link "user37" [href=/users/37]' in compact
    assert 'e3 textbox "Email" [value="a@b.com", required]' in compact
    assert 'e4 button "More options" [expanded=false]' in compact
    assert 'e5 button "Submit" [disabled]' in compact
    assert "showing 50/138, 88 omitted; snapshot_id=snap123" in compact
    # Verify >=75% character reduction vs legacy JSON
    assert len(compact) <= len(legacy_json) * 0.25


@pytest.mark.parametrize(
    "bad_script",
    [
        "import os\nreturn os.getcwd()",
        "from pathlib import Path\nreturn str(Path.cwd())",
        "return page.__class__.__mro__",
        "return eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd')",
        "return globals()",
        "return getattr(page, '_page')",
    ],
)
def test_run_script_ast_sandbox_rejects_escapes(bad_script: str) -> None:
    with pytest.raises(BrowserScriptError) as exc_info:
        validate_browser_script_ast(bad_script)
    assert exc_info.value.code == "script_sandbox_violation"


class _FakeLocator:
    def __init__(self, key: str, state: dict[str, Any]) -> None:
        self._key = key
        self._state = state

    async def fill(self, value: str, **kwargs: Any) -> None:
        self._state["fills"].append((self._key, value))

    async def click(self, **kwargs: Any) -> None:
        self._state["clicks"].append(self._key)

    async def all_inner_texts(self) -> list[str]:
        return list(self._state["rows"])

    async def inner_text(self, **kwargs: Any) -> str:
        return self._state["rows"][0]


class _FakePage:
    def __init__(self) -> None:
        self.url = "https://example.com/start"
        self._title = "Start Page"
        self.state: dict[str, Any] = {
            "fills": [],
            "clicks": [],
            "rows": ["Item A: 10", "Item B: 25", "Item C: 5"],
        }

    def get_by_label(self, text: str, **kwargs: Any) -> _FakeLocator:
        return _FakeLocator(f"label:{text}", self.state)

    def get_by_role(self, role: str, **kwargs: Any) -> _FakeLocator:
        return _FakeLocator(f"role:{role}:{kwargs.get('name')}", self.state)

    def get_by_text(self, text: str, **kwargs: Any) -> _FakeLocator:
        return _FakeLocator(f"text:{text}", self.state)

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(f"css:{selector}", self.state)

    async def goto(self, url: str, **kwargs: Any) -> None:
        self.url = url
        self._title = "Loaded"

    async def title(self) -> str:
        return self._title


async def test_run_script_executes_playwright_style_program_and_enforces_origin_policy() -> None:
    page = _FakePage()
    script = """
await page.getByLabel("Search").fill(args["q"])
await page.getByRole("button", name="Go").click()
rows = await page.locator(".row").allInnerTexts()
filtered = [r for r in rows if "25" in r]
print("matched", len(filtered))
return {"matched": filtered}
"""
    res = await run_browser_script(
        page,
        script,
        args={"q": "widgets"},
        allowed_origins=("https://example.com",),
    )
    assert res["result"] == {"matched": ["Item B: 25"]}
    assert res["logs"] == ["matched 1"]
    assert page.state["fills"] == [("label:Search", "widgets")]
    assert page.state["clicks"] == ["role:button:Go"]

    # Origin policy enforced on page.goto inside run_script
    with pytest.raises(BrowserPolicyError):
        await run_browser_script(
            page,
            'await page.goto("https://evil.example.org/phish")',
            allowed_origins=("https://example.com",),
        )


async def test_browser_use_tool_run_script_requires_approval_and_invalidates_snapshot(
    tmp_path: Path,
) -> None:
    approval = MagicMock()
    approval.request = AsyncMock(return_value=SimpleNamespace(__bool__=lambda s: True))
    runtime = SimpleNamespace(
        llm=None,
        builtin_args=SimpleNamespace(KIMI_WORK_DIR=str(tmp_path)),
    )
    session = SimpleNamespace(dir=tmp_path)
    manager = MagicMock()
    manager.config = SimpleNamespace(allowed_origins=(), blocked_origins=())
    state = SimpleNamespace(last_used=0.0, page=_FakePage())
    manager.get_session = AsyncMock(return_value=state)
    manager.run_script = AsyncMock(return_value={"result": 42, "url": "https://example.com", "title": "OK"})
    manager.invalidate_snapshot = AsyncMock()

    tool = BrowserUse(runtime, approval, session, manager=manager)  # type: ignore[arg-type]
    out = await tool(Params(action="run_script", script="return 42"))
    assert isinstance(out, ToolOk)
    assert orjson.loads(out.output)["result"] == 42
    approval.request.assert_awaited_once()
    assert approval.request.call_args.args[1] == "browser_use:run_script"
    manager.invalidate_snapshot.assert_awaited_once_with(state)
