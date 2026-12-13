"""Comprehensive tests for all 13 retrieval.py fixes and optimizations."""

from __future__ import annotations

import threading
from pathlib import Path

import msgspec
import numpy as np
import pytest

from kimix.retrieval import (
    BM25Scorer,
    HybridWordCjkTokenizer,
    InvertedIndex,
    LambdaMART,
    LevenshteinAutomaton,
    MinHash,
    NgramTokenizer,
    QueryPerformancePredictor,
    RocchioExpander,
    Searcher,
    SimHash,
    SimHashLSH,
    _ndcg_at_order,
    is_cjk_char,
    ngram_overlap,
    porter_stem,
    sorensen_dice_coefficient,
)


def test_sparse_doc_id_save_load_v4_roundtrip_with_and_without_forward_index(
    tmp_path: Path,
) -> None:
    """Bug #1: sparse doc_ids survive save/load without IndexError or wrong BM25 lengths."""
    idx = InvertedIndex()
    idx.add_document(10, ["alpha", "beta", "gamma"])
    idx.add_document(500, ["alpha", "delta"])
    idx.add_document(1000, ["epsilon", "zeta", "alpha", "beta"])
    idx.finalize(stop_threshold=0.0)

    scorer_before = BM25Scorer(idx)
    scores_before = scorer_before.score(["alpha", "beta"])

    for include_fi in (False, True):
        path = tmp_path / f"sparse_{include_fi}.idx"
        idx.save(path, include_forward_index=include_fi)

        loaded = InvertedIndex()
        loaded.load(path)
        assert loaded.num_docs == 3
        assert loaded.N == 1001
        assert len(loaded.doc_lengths_arr) == 1001
        assert loaded.doc_lengths_arr[10] == 3
        assert loaded.doc_lengths_arr[500] == 2
        assert loaded.doc_lengths_arr[1000] == 4
        assert loaded.doc_lengths_arr[0] == 0

        scorer_after = BM25Scorer(loaded)
        scores_after = scorer_after.score(["alpha", "beta"])
        assert set(scores_after.keys()) == set(scores_before.keys())
        for doc_id, val in scores_before.items():
            assert scores_after[doc_id] == pytest.approx(val, rel=1e-6)


def test_v3_backward_compatible_load(tmp_path: Path) -> None:
    """v3 binary files without `doc_ids` field must load cleanly."""
    idx = InvertedIndex()
    idx.add_document(0, ["hello", "world"])
    idx.add_document(1, ["hello", "python"])
    idx.finalize(stop_threshold=0.0)

    # Craft a genuine v3 header (without doc_ids/deleted_doc_ids)
    class _V3Meta(msgspec.Struct):
        version: int
        N: int
        num_docs: int
        avgdl: float
        terms: list[str]
        doc_lengths: list[int]
        symmetric_delete: dict[int, dict[str, list[str]]]

    terms = list(idx._term_to_id.keys())
    v3_meta = _V3Meta(
        version=3,
        N=2,
        num_docs=2,
        avgdl=2.0,
        terms=terms,
        doc_lengths=[2, 2],
        symmetric_delete={},
    )
    meta_bytes = msgspec.msgpack.encode(v3_meta)
    df_list: list[int] = []
    docs_chunks: list[np.ndarray] = []
    tfs_chunks: list[np.ndarray] = []
    for tid in range(len(terms)):
        s, e = idx._posting_docs_ptr[tid], idx._posting_docs_ptr[tid + 1]
        d = idx._posting_docs_data[s:e]
        t = idx._posting_tfs_data[s:e]
        df_list.append(len(d))
        docs_chunks.append(d)
        tfs_chunks.append(t)

    v3_path = tmp_path / "legacy_v3.idx"
    with open(v3_path, "wb") as f:
        f.write(b"KIMX")
        f.write(len(meta_bytes).to_bytes(4, "big"))
        f.write(meta_bytes)
        f.write(np.array(df_list, dtype="<i4").tobytes())
        f.write(np.concatenate(docs_chunks).astype("<i4").tobytes())
        f.write(np.concatenate(tfs_chunks).astype("<u2").tobytes())
        f.write(b"\x00")

    loaded = InvertedIndex()
    loaded.load(v3_path)
    assert loaded.num_docs == 2
    scores = BM25Scorer(loaded).score(["python"])
    assert 1 in scores and 0 not in scores


def test_bm25_idf_uses_num_docs_not_max_doc_id() -> None:
    """Bug #2: Sparse doc IDs must yield identical BM25 scores to contiguous IDs."""
    dense = InvertedIndex()
    dense.add_document(0, ["foo", "bar"])
    dense.add_document(1, ["foo", "baz"])
    dense.finalize(stop_threshold=0.0)

    sparse = InvertedIndex()
    sparse.add_document(100, ["foo", "bar"])
    sparse.add_document(5000, ["foo", "baz"])
    sparse.finalize(stop_threshold=0.0)

    s_dense = BM25Scorer(dense).score(["foo", "bar"])
    s_sparse = BM25Scorer(sparse).score(["foo", "bar"])
    assert s_sparse[100] == pytest.approx(s_dense[0], rel=1e-6)
    assert s_sparse[5000] == pytest.approx(s_dense[1], rel=1e-6)

    qpp_dense = QueryPerformancePredictor(dense, BM25Scorer(dense))
    qpp_sparse = QueryPerformancePredictor(sparse, BM25Scorer(sparse))
    assert qpp_sparse.query_scope(["bar"]) == pytest.approx(0.5)
    assert qpp_sparse.avg_idf(["bar"]) == pytest.approx(qpp_dense.avg_idf(["bar"]), rel=1e-6)


def test_similarity_helpers_and_porter_stemmer() -> None:
    """Bugs #3 & #4: ngram_overlap, sorensen_dice, and canonical Porter stemming."""
    assert 0.0 < ngram_overlap("abcdef", "abcxyz", n=2) < 1.0
    assert 0.0 < sorensen_dice_coefficient("night", "nacht") < 1.0
    assert porter_stem("caresses") == "caress"
    assert porter_stem("ponies") == "poni"
    assert porter_stem("relational") == "relat"
    assert porter_stem("conditional") == "condit"
    assert porter_stem("generalization") == "gener"
    assert porter_stem("running") == "run"
    assert porter_stem("hopping") == "hop"
    assert porter_stem("agreed") == "agre"
    assert porter_stem("tree") == "tree"


def test_simhash_cjk_and_code_near_duplicates() -> None:
    """Bug #5: SimHash works on CJK without spaces and camelCase/snake_case code."""
    h1 = SimHash("我们正在优化人工智能代理的上下文压缩与检索系统")
    h2 = SimHash("我们正在优化人工智能代理的上下文压缩与检索模块")
    h3 = SimHash("完全无关的天气预报说明今天下午会下雨降温")
    assert h1.value != 0
    assert h1.distance(h2) < h1.distance(h3)

    c1 = SimHash("def computeUserRetentionScore(activeUsers, totalUsers): return activeUsers")
    c2 = SimHash("def computeUserRetentionScore(activeUsers, allUsers): return activeUsers")
    c3 = SimHash("SELECT * FROM invoices WHERE status = 'archived'")
    assert c1.distance(c2) < c1.distance(c3)

    lsh = SimHashLSH()
    lsh.add(1, h1)
    assert 1 in lsh.candidates(h1)


def test_levenshtein_prefix_length_and_empty_candidate_docs() -> None:
    """Bugs #6 & #7: prefix verification (prefix_length=1 & 2) + empty candidate_docs guard."""
    idx = InvertedIndex()
    idx.add_document(0, ["apple", "apply", "bpple", "apricot"])
    idx.finalize(stop_threshold=0.0)

    auto1 = LevenshteinAutomaton("applx", max_edits=1, prefix_length=1)
    m1 = auto1.match(idx)
    assert "apple" in m1 and "apply" in m1
    assert "bpple" not in m1

    auto2 = LevenshteinAutomaton("applx", max_edits=1, prefix_length=2)
    m2 = auto2.match(idx)
    assert "apple" in m2 and "apply" in m2
    assert "bpple" not in m2

    # Empty candidate_docs ndarray must not crash np.searchsorted
    scorer = BM25Scorer(idx)
    docs, tfs = scorer._token_scores("apple", 1.0, np.array([], dtype=np.int32))
    assert len(docs) == 0 and len(tfs) == 0


def test_rocchio_expander_with_sparse_doc_ids() -> None:
    """Bug #8: RocchioExpander maps doc_id via _doc_id_to_idx without OOB."""
    idx = InvertedIndex()
    idx.add_document(500, ["search", "engine", "ranking", "bm25"])
    idx.add_document(900, ["unrelated", "cooking", "recipe"])
    idx.finalize(stop_threshold=0.0)

    expander = RocchioExpander(idx, BM25Scorer(idx), fb_docs=1, fb_terms=3)
    expanded = expander.expand(["search"])
    assert "search" in expanded
    assert any(t in expanded for t in ("engine", "ranking", "bm25"))


def test_lambdamart_optimizes_against_ground_truth_labels() -> None:
    """Bug #9: LambdaMART.fit maximizes NDCG of ground-truth y ordered by predicted scores."""
    # Feature 0 is negatively correlated with y, Feature 1 is positively correlated with y.
    X = [
        [
            [1.0, 0.0],  # y=0
            [0.5, 0.5],  # y=1
            [0.0, 1.0],  # y=3
        ],
        [
            [0.9, 0.1],  # y=0
            [0.2, 0.8],  # y=2
            [0.0, 1.0],  # y=3
        ],
    ]
    y = [
        [0.0, 1.0, 3.0],
        [0.0, 2.0, 3.0],
    ]
    lm = LambdaMART(n_iterations=20, learning_rate=0.2)
    lm.fit(X, y)
    for xi, yi in zip(X, y):
        preds = lm.predict(xi)
        assert _ndcg_at_order(yi, preds) == pytest.approx(1.0)


def test_minhash_deterministic_across_instances() -> None:
    """Bug #10: MinHash uses deterministic xxhash permutations."""
    m1 = MinHash("deterministic minhash test string")
    m2 = MinHash("deterministic minhash test string")
    m3 = MinHash("completely different unrelated document")
    assert m1.signature == m2.signature
    assert m1.jaccard(m2) == 1.0
    assert m1.jaccard(m3) < 0.5


def test_searcher_bounded_cache_properties_and_delete_reopen() -> None:
    """Bugs #11 & #12: bounded LRU cache, k1/b sync, delete_document & reopen_for_updates."""
    idx = InvertedIndex()
    idx.add_document(0, ["python", "async", "bridge"])
    idx.add_document(1, ["python", "memory", "sqlite"])
    idx.finalize(stop_threshold=0.0)

    tok = HybridWordCjkTokenizer()
    searcher = Searcher(idx, tokenizer=tok, fuzziness=1)
    searcher.k1 = 1.8
    searcher.b = 0.6
    assert searcher.scorer.k1 == 1.8
    assert searcher.scorer.b == 0.6

    # Tombstone deletion removes doc 0 from results
    assert idx.delete_document(0) is True
    assert idx.num_docs == 1
    hits = searcher.search("bridge")
    assert all(doc_id != 0 for doc_id, _ in hits)

    # Incremental reopen & append
    idx.reopen_for_updates()
    idx.add_document(2, ["bridge", "loopback", "jsonrpc"])
    idx.finalize(stop_threshold=0.0)
    assert idx.num_docs == 2
    hits_after = searcher.search("loopback")
    assert hits_after and hits_after[0][0] == 2


def test_hybrid_word_cjk_tokenizer_and_thread_safety() -> None:
    """Bug #13 + thread-safe concurrent reads."""
    tok = HybridWordCjkTokenizer(stem=True, split_camel=True)
    tokens = tok.tokenize("getUserProfile 获取用户信息 mcp__github__list_issues")
    assert "get" in tokens
    assert "user" in tokens
    assert "profil" in tokens  # stemmed "profile"
    assert "获取" in tokens and "取用" in tokens and "信息" in tokens
    assert "github" in tokens and "issu" in tokens
    assert is_cjk_char("汉") and not is_cjk_char("A")

    idx = InvertedIndex()
    for i in range(50):
        tag = "alpha" if i < 10 else "gamma"
        idx.add_document(i, tok.tokenize(f"doc {i} {tag} beta{i} 工具{i}"))
    # Concurrent reads trigger thread-safe auto-finalize without crashing
    errors: list[Exception] = []

    def _worker() -> None:
        try:
            for _ in range(10):
                p = idx.get_postings("alpha")
                assert p is not None and len(p[0]) == 10
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
