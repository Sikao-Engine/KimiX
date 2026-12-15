"""Behavior-equivalence gate for Block B (JSONL search tokenizer + index).

Runs the same inputs/scenarios through ``kimi_cli.soul.jsonl_search`` with
the native gate forced on and off and asserts identical results (including
float scores and exception types).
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
    "Compile my_app 2.0",
    "关于Python安装",
    "日本語の検索",
    "a_b-c.d",
    "e\u0301 é ① Ⅻ ² 𠀀𠀁x",
    "hello, world!",
    "\ud800 lone surrogate",
    "ＡＢＣ fullwidth",
    "关于Python安装" * 20,
    "\u0558\u058b\u058c \u209d\U000107bb\U0003d000",
]


def _turn(turn_id: int, text: str, **extra) -> dict:
    turn = {
        "turn_id": turn_id,
        "role": "user",
        "text": text,
        "timestamp": 100.0 + turn_id,
        "is_compacted": False,
    }
    turn.update(extra)
    return turn


def test_tokenize_equivalence():
    import kimi_cli.soul.jsonl_search as mod

    rng = random.Random(5150)
    alphabet = "aZ0_中文日한 -①Ⅻ²" + "𠀀\U0002a6df\u0301é\u0558\U0003d000"
    cases = list(CORPUS) + [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
        for _ in range(500)
    ]
    for text in cases:
        restore = _force_gate(mod, True)
        try:
            native = mod.tokenize(text)
        finally:
            restore()
        restore = _force_gate(mod, False)
        try:
            python = mod.tokenize(text)
        finally:
            restore()
        assert native == python, repr(text)
    # Non-str tokenize keeps TypeError on both paths.
    for bad in (None, 123, b"abc"):
        outcomes = []
        for state in (True, False):
            restore = _force_gate(mod, state)
            try:
                mod.tokenize(bad)
                outcomes.append(None)
            except Exception as exc:  # noqa: BLE001
                outcomes.append(type(exc).__name__)
            finally:
                restore()
        assert outcomes[0] == outcomes[1], (bad, outcomes)


def _scenario(mod) -> dict:
    out: dict = {}
    out["tokens"] = [mod.tokenize(t) for t in CORPUS]
    idx = mod.InvertedSearchIndex()
    turns = [
        _turn(0, "How do I compile Python?"),
        _turn(1, "Use pyinstaller or cx_Freeze.", role="assistant"),
        _turn(2, "python python python", prune_ref="p2"),
        _turn(3, "python with a much longer explanation about packaging and deployment"),
        _turn(4, "关于Python安装和配置"),
        _turn(5, "日本語の検索テストです"),
        _turn(6, "OLD 日 50%"),
        _turn(7, "other", prune_ref="p7"),
    ]
    for t in turns:
        idx.add_turn(t)
    # Duplicate + non-str error parities.
    try:
        idx.add_turn(_turn(0, "dup"))
        out["dup"] = None
    except Exception as exc:  # noqa: BLE001
        out["dup"] = (type(exc).__name__, str(exc))
    try:
        idx.add_turn({"turn_id": 99, "text": 123})
        out["bad_text"] = None
    except Exception as exc:  # noqa: BLE001
        out["bad_text"] = (type(exc).__name__, str(exc))

    queries = [
        ("compile Python", {}),
        ("python", {}),
        ("python", {"top_k": 1}),
        ("python", {"top_k": 0}),
        ("python", {"top_k": -1}),
        ("python", {"top_k": 100}),
        ("日本語", {}),
        ("配置", {}),
        ("progress done", {}),
        ("progress missing python", {}),
        ("progress missing python", {"min_match_ratio": 0.75}),
        ("progress missing python", {"allow_or_fallback": False}),
        ("", {}),
        ("   ", {}),
        # literal fallback queries
        ("50%", {}),
        ('"hello"', {}),
        ("a_b", {}),
        ("AND", {}),
        ("TODO: fix", {}),
        ("日", {}),
        ("日本語x中", {}),
    ]
    results = []
    for query, kwargs in queries:
        results.append(
            (
                query,
                kwargs,
                idx.search(query, **kwargs),
            )
        )
    out["searches"] = results
    out["counters"] = (
        idx.add_turn_calls,
        idx.search_calls,
        idx.fallback_search_calls,
    )
    # Compaction + reads + prune refs.
    idx.mark_compacted(2)
    out["search_after_compact"] = idx.search("python", top_k=5)
    out["turns"] = idx.turns
    out["turn_count"] = idx.turn_count
    out["get_turn"] = (idx.get_turn(1), idx.get_turn(999))
    out["prune"] = (
        idx.has_prune_ref("p2"),
        idx.has_prune_ref("nope"),
        idx.get_by_prune_ref("p2"),
        idx.get_by_prune_ref("nope"),
    )
    # Incremental add after a search, with normalized-text cache populated.
    idx.add_turn(_turn(8, "NEW 日 50% python"))
    out["after_add"] = idx.search("日", top_k=3)
    out["after_add_python"] = idx.search("python", top_k=5)
    out["final_counters"] = (
        idx.add_turn_calls,
        idx.search_calls,
        idx.fallback_search_calls,
    )
    return out


def test_index_scenario_equivalence():
    import kimi_cli.soul.jsonl_search as mod

    restore = _force_gate(mod, True)
    try:
        native = _scenario(mod)
    finally:
        restore()
    restore = _force_gate(mod, False)
    try:
        python = _scenario(mod)
    finally:
        restore()
    assert native == python


def test_index_fuzz_equivalence():
    import kimi_cli.soul.jsonl_search as mod

    rng = random.Random(2024)
    words = ["alpha", "beta", "gamma", "python", "中文", "测试", "x", "_test", "関数"]
    docs = []
    for tid in range(40):
        docs.append(_turn(tid, " ".join(rng.choice(words) for _ in range(rng.randint(1, 15)))))
    queries = []
    for _ in range(80):
        q = " ".join(rng.choice(words[:7]) for _ in range(rng.randint(1, 4)))
        queries.append((q, rng.randint(1, 5), rng.choice([True, False]),
                        rng.choice([0.5, 0.6, 0.75, 1.0])))

    def run(state: bool):
        restore = _force_gate(mod, state)
        try:
            idx = mod.InvertedSearchIndex()
            for t in docs:
                idx.add_turn(t)
            return [
                idx.search(q, top_k, allow_or_fallback=allow, min_match_ratio=ratio)
                for q, top_k, allow, ratio in queries
            ]
        finally:
            restore()

    assert run(True) == run(False)
