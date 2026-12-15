"""Behavior-equivalence gate for Block C (browser compact snapshot renderer).

Runs the same inputs through ``kimi_cli.tools.browser_use.backend`` with the
native gate forced on and off and asserts character-identical strings and
matching exception types.
"""

from __future__ import annotations

import pytest

from kimi_cli.native_loader import NATIVE_AVAILABLE

pytestmark = pytest.mark.skipif(
    not NATIVE_AVAILABLE,
    reason="native runtime not staged — run 'python tools\\sync_native.py' first",
)


def _force_gate(module, state: bool):
    attr = "_native_use_native"
    original = getattr(module, attr, None)
    setattr(module, attr, lambda kernel: state)
    return lambda: setattr(module, attr, original) if original is not None else delattr(
        module, attr
    )


FIXTURE = [
    {
        "element": 1,
        "tag": "input",
        "role": "checkbox",
        "label": "Select user37",
        "value": None,
        "checked": True,
    },
    {
        "element": 2,
        "tag": "a",
        "role": "link",
        "label": "user37",
        "href": "/users/37",
    },
    {
        "element": 3,
        "tag": "input",
        "role": "email",
        "label": "Email",
        "value": "a@b.com",
        "required": True,
    },
    {
        "element": 4,
        "tag": "button",
        "role": "button",
        "label": "More options",
        "expanded": False,
    },
    {
        "element": 5,
        "tag": "button",
        "role": "button",
        "label": "Submit",
        "disabled": True,
    },
]

KW = {
    "url": "https://example.com/users",
    "title": "Users",
    "tab": 1,
    "tab_count": 2,
    "element_total": 138,
    "snapshot_id": "snap123",
}


class _GetDict(dict):
    def get(self, key, default=None):
        if key == "label":
            return "OVERRIDDEN"
        return super().get(key, default)


class _ContainsDict(dict):
    def __contains__(self, key):
        if key == "expanded":
            return False
        return super().__contains__(key)


class _GetItemDict(dict):
    def __getitem__(self, key):
        if key == "expanded":
            return False
        return super().__getitem__(key)


def _call(mod, state, elements, **extra):
    kwargs = dict(KW)
    kwargs.update(extra)
    restore = _force_gate(mod, state)
    try:
        return mod.render_compact_snapshot(elements=elements, **kwargs)
    except Exception as exc:  # noqa: BLE001
        return (type(exc).__name__, str(exc))
    finally:
        restore()


def test_render_compact_snapshot_equivalence():
    import kimi_cli.tools.browser_use.backend as mod

    cases = [
        (FIXTURE, {}),
        ([], {"element_total": 10}),
        ([], {"console": ["a", "b"], "network_failures": [{"x": 1}]}),
        ([], {"console": {"a": 1}}),
        ([], {"tab": 3, "tab_count": 4, "title": "", "url": "", "snapshot_id": ""}),
        ([
            {"element": 1, "tag": "p", "role": "text", "label": " a\nb "},
            {"element": 2, "tag": "p", "role": "text", "label": "中" * 121},
            {"element": 3, "tag": "input", "role": "text", "label": "V",
             "value": "v" * 81, "selected": True, "expanded": True},
            {"element": 4, "tag": "input", "role": "checkbox", "label": "C",
             "checked": False, "readonly": True, "required": True},
            {"element": 5, "tag": "textarea", "role": "text", "label": "T",
             "value": "a\"b\nc", "disabled": True},
        ], {}),
        ([{"element": "12", "tag": "select", "role": "dropdown",
           "label": "\u3000x\u00a0", "value": "y"}], {}),
        ([_GetDict(element=1, tag="p", role="text", label="orig"),
          _ContainsDict(element=2, tag="button", role="button",
                        expanded=True),
          _GetItemDict(element=3, tag="button", role="button",
                       expanded=True)], {}),
        # error cases
        ([{"element": "abc"}], {}),
        ([{"element": None}], {}),
        ([], {"console": 5}),
    ]
    for elements, extra in cases:
        native = _call(mod, True, elements, **extra)
        python = _call(mod, False, elements, **extra)
        assert native == python, (elements, extra, native, python)


def test_render_compact_snapshot_unicode_whitespace_equivalence():
    import kimi_cli.tools.browser_use.backend as mod

    elements = [
        {"element": 1, "tag": "p", "role": "text",
         "label": "\u00a0x\u200by\u3000"},
        {"element": 2, "tag": "p", "role": "text",
         "label": "\ud800lone\udfff"},
    ]
    native = _call(mod, True, elements)
    python = _call(mod, False, elements)
    assert native == python
