"""Behavior-equivalence gate for Block A (hybrid tokenizer + Porter stemmer).

Runs the SAME inputs through ``kimix.retrieval`` with the native gate forced
on and off and asserts identical results (values and exception types).
"""

from __future__ import annotations

import random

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


CORPUS = [
    "",
    "getUserProfile 获取用户信息 mcp__github__list_issues",
    "XMLHttpRequest",
    "get2HTTPResponse",
    "ABCdef",
    "Compile my_app 2.0",
    "日本語の検索",
    "你好世界",
    "é É À Ü ñ",
    "Привет мир",
    "emoji 🎉 test",
    "e\u0301 combining",
    "\ud800 lone surrogate",
    "a" * 130,
    "中" * 50,
]

WORDS = [
    "caresses", "ponies", "ties", "relational", "conditional", "running",
    "tree", "a", "xy", "dying", "lying", "generalization", "ÉCOLE",
    "Привет", "aé", "",
]
# NUL before y is a non-empty previous consonant in Python _is_vowel.
WORDS += [
    "b" + chr(0) + "yy",
    "B" + chr(0) + "YY",
    "y" + chr(0) + "Y5D" + chr(1) + "QCg_C1py",
]


def _tokenize_corpus():
    rng = random.Random(31337)
    words = list(WORDS)
    words.extend(
        "".join(rng.choice("abcdefghijklmnopqrstuvwxyz")
                for _ in range(rng.randint(0, 18)))
        for _ in range(1000)
    )
    return words


def test_hybrid_tokenize_equivalence():
    import kimix.retrieval as mod

    tok_cases = [
        (stem, split)
        for stem in (False, True)
        for split in (False, True)
    ]
    for text in CORPUS:
        for stem, split in tok_cases:
            restore = _force_gate(mod, True)
            try:
                native = mod.HybridWordCjkTokenizer(
                    stem=stem, split_camel=split
                ).tokenize(text)
            finally:
                restore()
            restore = _force_gate(mod, False)
            try:
                python = mod.HybridWordCjkTokenizer(
                    stem=stem, split_camel=split
                ).tokenize(text)
            finally:
                restore()
            assert native == python, (repr(text), stem, split, native, python)


def test_porter_stem_equivalence():
    import kimix.retrieval as mod

    for word in _tokenize_corpus():
        mod.porter_stem.cache_clear()
        restore = _force_gate(mod, True)
        try:
            native = mod.porter_stem(word)
        finally:
            restore()
        restore = _force_gate(mod, False)
        try:
            python = mod.porter_stem(word)
        finally:
            restore()
        assert native == python, word


def test_is_cjk_char_unchanged():
    import kimix.retrieval as mod

    for cp in (0x41, 0x4E00, 0xAC00, 0x3000, 0x3200, 0x20000, 0x1F600):
        restore = _force_gate(mod, True)
        try:
            native = mod.is_cjk_char(chr(cp))
        finally:
            restore()
        restore = _force_gate(mod, False)
        try:
            python = mod.is_cjk_char(chr(cp))
        finally:
            restore()
        assert native == python, hex(cp)


def test_exception_parity():
    import kimix.retrieval as mod

    for word in ("ÉCOLE", "aé"):
        restore = _force_gate(mod, True)
        try:
            native = mod.porter_stem(word)
        finally:
            restore()
        restore = _force_gate(mod, False)
        try:
            python = mod.porter_stem(word)
        finally:
            restore()
        assert native == python
