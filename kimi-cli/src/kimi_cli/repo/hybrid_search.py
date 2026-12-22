"""Repository-wide hybrid retrieval (Phase 3 §2.5).

Indexes non-ignored workspace files/symbols and fuses four signals via
Reciprocal Rank Fusion (RRF):

1. lexical BM25 (``kimix.retrieval`` ``HybridWordCjkTokenizer`` + ``BM25Scorer``
   when warmed on the main thread; zero-dependency pure-Python BM25 fallback
   when the heavy stack is not available);
2. AST/symbol exact & fuzzy matching (``rapidfuzz``);
3. git-recency / dirty-worktree boost;
4. optional :class:`DenseEmbedder` (off by default).

IMPORTANT (AGENTS.md): ``kimix.retrieval`` (numpy/OpenBLAS) is warmed via
``warm_hybrid_search_import()`` / ``warm_retrieval_import()`` on the main
thread at startup.  The worker-thread code path NEVER imports it lazily — if
it was not warmed, the retriever uses the pure-Python BM25 fallback instead.
"""

from __future__ import annotations

import asyncio
import math
import os
import subprocess
import sys
import threading
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import regex as re
from rapidfuzz import fuzz

from kimi_cli.repo.repo_map import (
    FileRecord,
    ensure_repo_map,
    load_repo_map_records,
)
from kimi_cli.utils.retrieval_ignore import load_repo_config
from kimi_cli.utils.tokens import count_tokens

RRF_K = 60
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]+")
_CALL_RE = re.compile(r"\b([A-Za-z_$][\w$]*)\s*\(")


@runtime_checkable
class DenseEmbedder(Protocol):
    """Optional dense embedding backend (off by default)."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(slots=True)
class Chunk:
    id: int
    rel_path: str
    symbol: str | None
    start_line: int
    end_line: int
    text: str
    language: str = ""
    is_summary: bool = False
    token_cost: int = 0


@dataclass(slots=True)
class SearchResult:
    rel_path: str
    symbol: str | None
    start_line: int
    end_line: int
    score: float
    signals: dict[str, float] = field(default_factory=dict)
    text: str = ""
    language: str = ""
    token_cost: int = 0


# ── warm import management ─────────────────────────────────────────────────

_RETRIEVAL_WARMED = False
_RETRIEVAL_MODULE: Any | None = None
_BACKEND_CLASSES: tuple[Any, Any, Any] | None = None


def warm_hybrid_search_import() -> bool:
    """Warm ``kimix.retrieval`` on the calling (main) thread.

    Never raises.  Returns True when the accelerated backend is available.
    """
    global _RETRIEVAL_WARMED, _RETRIEVAL_MODULE, _BACKEND_CLASSES
    try:
        from kimi_cli.tools.tool_search.index import warm_retrieval_import

        if not warm_retrieval_import():
            return False
        import kimix.retrieval as retrieval_mod

        _RETRIEVAL_MODULE = retrieval_mod
        _BACKEND_CLASSES = (
            retrieval_mod.HybridWordCjkTokenizer,
            retrieval_mod.InvertedIndex,
            retrieval_mod.BM25Scorer,
        )
        _RETRIEVAL_WARMED = True
        return True
    except Exception:
        return False


def _select_backend(warmed: bool, modules: dict[str, Any]) -> Any | None:
    """Pure helper: pick ``kimix.retrieval`` only when warmed/loaded."""
    if not warmed:
        return None
    return modules.get("kimix.retrieval")


def _bind_loaded_backend() -> tuple[Any, Any, Any] | None:
    """Resolve backend classes WITHOUT importing ``kimix.retrieval``."""
    global _BACKEND_CLASSES, _RETRIEVAL_MODULE, _RETRIEVAL_WARMED
    if _BACKEND_CLASSES is not None:
        return _BACKEND_CLASSES
    # Only consult sys.modules: an already-warmed module (CLI startup calls
    # warm_retrieval_import before asyncio.run) is a cheap cache hit and does
    # not trigger a heavy import from a worker thread.
    mod = sys.modules.get("kimix.retrieval")
    if mod is None and _RETRIEVAL_MODULE is not None:
        mod = _RETRIEVAL_MODULE
    if mod is None:
        return None
    try:
        _BACKEND_CLASSES = (
            getattr(mod, "HybridWordCjkTokenizer"),
            getattr(mod, "InvertedIndex"),
            getattr(mod, "BM25Scorer"),
        )
        _RETRIEVAL_MODULE = mod
        _RETRIEVAL_WARMED = True
        return _BACKEND_CLASSES
    except Exception:
        return None


# ── pure-Python fallback tokenizer / BM25 ──────────────────────────────────


def _fallback_tokenize(text: str) -> list[str]:
    if not text:
        return []
    prepared = _CAMEL_RE.sub(" ", text).lower()
    if not prepared.isascii():
        prepared = unicodedata.normalize("NFKC", prepared)
    tokens = _WORD_RE.findall(prepared)
    for run in _CJK_RE.findall(prepared):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tokens


class _FallbackBM25:
    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 0.0

    def fit(self, docs: list[list[str]]) -> None:
        self._docs = [Counter(tokens) for tokens in docs]
        df: Counter[str] = Counter()
        total = 0
        for counts in self._docs:
            total += sum(counts.values())
            for term in counts:
                df[term] += 1
        self._df = df
        self._avgdl = total / len(docs) if docs else 0.0

    def score(self, query_tokens: list[str]) -> dict[int, float]:
        scores: dict[int, float] = {}
        if not self._docs or not query_tokens:
            return scores
        n_docs = len(self._docs)
        q_counts = Counter(query_tokens)
        for doc_id, counts in enumerate(self._docs):
            dl = sum(counts.values()) or 1
            score = 0.0
            for term, q_weight in q_counts.items():
                tf = counts.get(term, 0)
                if tf <= 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / (self._avgdl or 1.0))
                score += q_weight * idf * tf * (self.k1 + 1.0) / denom
            if score > 0:
                scores[doc_id] = score
        return scores


# ── git boost ──────────────────────────────────────────────────────────────


def _git_run(work_dir: Path, args: list[str], timeout: float = 3.0) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(work_dir), *args],
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", errors="replace")
    except Exception:
        return None


def compute_git_boost(work_dir: str | Path) -> dict[str, float]:
    """Return ``rel_path -> boost`` for dirty files and recent commits."""
    root = Path(str(work_dir)).resolve()
    boosts: dict[str, float] = {}
    status = _git_run(root, ["status", "--porcelain"])
    if status is not None:
        for line in status.splitlines():
            if len(line) < 3:
                continue
            path_text = line[2:].strip()
            if " -> " in path_text:
                path_text = path_text.split(" -> ", 1)[1].strip()
            path_text = path_text.strip('"').replace("\\", "/")
            if path_text:
                boosts[path_text] = max(boosts.get(path_text, 0.0), 1.0)
    log = _git_run(
        root, ["log", "-5", "--name-only", "--pretty=format:__COMMIT__"]
    )
    if log is not None:
        recency = 0
        seen_commits = 0
        for line in log.splitlines():
            line = line.strip()
            if not line:
                continue
            if line == "__COMMIT__":
                recency = 0
                seen_commits += 1
                continue
            boost = max(0.2, 0.6 - recency * 0.08)
            rel = line.replace("\\", "/")
            if boosts.get(rel, 0.0) < boost:
                boosts[rel] = boost
            recency += 1
    return boosts


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0 or nb <= 0:
        return 0.0
    return dot / (na * nb)


# ── hybrid index ───────────────────────────────────────────────────────────


class HybridSearchIndex:
    """In-memory hybrid index built from the workspace repo map."""

    def __init__(
        self,
        work_dir: str | Path,
        *,
        dense_embedder: DenseEmbedder | None = None,
        git_boost: dict[str, float] | None = None,
        max_symbols_per_file: int = 40,
    ) -> None:
        self.work_dir = Path(str(work_dir)).resolve()
        self.dense_embedder = dense_embedder
        self._git_boost = git_boost
        self.max_symbols_per_file = max_symbols_per_file
        self._chunks: list[Chunk] = []
        self._backend: str = "fallback"
        self._tokenizer: Any = None
        self._index: Any = None
        self._scorer: Any = None
        self._fallback_bm25: _FallbackBM25 | None = None
        self._symbols: list[tuple[str, str, int]] = []  # (full_name, lower, chunk_id)
        self._dense_vectors: list[list[float]] | None = None
        self._chunks_by_file: dict[str, list[int]] = {}
        self._built = False

    def _tokenize(self, text: str) -> list[str]:
        if self._tokenizer is not None:
            try:
                return list(self._tokenizer.tokenize(text))
            except Exception:
                pass
        return _fallback_tokenize(text)

    def _git_boost_map(self) -> dict[str, float]:
        if self._git_boost is not None:
            return {k.replace("\\", "/"): float(v) for k, v in self._git_boost.items()}
        try:
            return compute_git_boost(self.work_dir)
        except Exception:
            return {}

    def _build_chunks(self, records: dict[str, FileRecord]) -> None:
        chunks: list[Chunk] = []
        for rel in sorted(records):
            rec = records[rel]
            try:
                raw = (self.work_dir / rel).read_text(encoding="utf-8", errors="replace")
                lines = raw.splitlines()
            except OSError:
                lines = []
            summary_parts = [rel]
            if rec.doc:
                summary_parts.append(rec.doc)
            if rec.imports:
                summary_parts.append("imports " + " ".join(rec.imports[:12]))
            if rec.symbols:
                summary_parts.append(
                    "symbols " + " ".join(sym.full_name for sym in rec.symbols[:20])
                )
            summary_text = " ".join(summary_parts)
            chunks.append(
                Chunk(
                    id=len(chunks),
                    rel_path=rel,
                    symbol=None,
                    start_line=1,
                    end_line=max(1, min(len(lines) or rec.line_count or 1, 120)),
                    text=summary_text[:2000],
                    language=rec.language,
                    is_summary=True,
                )
            )
            symbol_chunks = 0
            for sym in rec.symbols:
                if symbol_chunks >= self.max_symbols_per_file:
                    break
                if not lines:
                    break
                start = max(1, sym.line)
                end = min(len(lines), max(start, sym.end_line))
                snippet = "\n".join(lines[start - 1 : end])[:6000]
                if not snippet.strip():
                    continue
                text = f"{rel} {sym.full_name}\n{sym.signature}\n{sym.doc}\n{snippet}"
                chunks.append(
                    Chunk(
                        id=len(chunks),
                        rel_path=rel,
                        symbol=sym.full_name,
                        start_line=start,
                        end_line=end,
                        text=text[:7000],
                        language=rec.language,
                    )
                )
                symbol_chunks += 1
            if symbol_chunks == 0 and lines:
                end = min(len(lines), 80)
                snippet = "\n".join(lines[:end])[:6000]
                chunks.append(
                    Chunk(
                        id=len(chunks),
                        rel_path=rel,
                        symbol=None,
                        start_line=1,
                        end_line=end,
                        text=f"{rel} {rec.doc}\n{snippet}"[:7000],
                        language=rec.language,
                    )
                )
        self._chunks = chunks
        for chunk in chunks:
            chunk.token_cost = max(1, count_tokens(chunk.text))
            self._chunks_by_file.setdefault(chunk.rel_path, []).append(chunk.id)

    def _build_index(self) -> None:
        if not self._chunks:
            return
        backend = _bind_loaded_backend()
        docs_text = [chunk.text for chunk in self._chunks]
        if backend is not None:
            try:
                tokenizer_cls, index_cls, scorer_cls = backend
                tok = tokenizer_cls(stem=True, split_camel=True)
                idx = index_cls()
                for cid, text in enumerate(docs_text):
                    idx.add_document(cid, list(tok.tokenize(text)))
                idx.finalize(stop_threshold=0.0)
                self._tokenizer = tok
                self._index = idx
                self._scorer = scorer_cls(idx, k1=1.2, b=0.75)
                self._backend = "kimix"
                self._fallback_bm25 = None
                if self._tokenizer is not None:
                    pass
                return
            except Exception:
                # Fall through to the pure-Python BM25 fallback.
                self._tokenizer = None
                self._index = None
                self._scorer = None
                backend = None
        # Pure-Python fallback tokenization/BM25.
        docs_tokens: list[list[str]] = []
        for text in docs_text:
            if self._tokenizer is not None:
                try:
                    docs_tokens.append(list(self._tokenizer.tokenize(text)))
                    continue
                except Exception:
                    pass
            docs_tokens.append(_fallback_tokenize(text))
        bm25 = _FallbackBM25()
        bm25.fit(docs_tokens)
        self._fallback_bm25 = bm25
        self._backend = "fallback"

    def _build_symbol_index(self) -> None:
        self._symbols = []
        for chunk in self._chunks:
            if chunk.symbol:
                self._symbols.append((chunk.symbol, chunk.symbol.lower(), chunk.id))
                if "." in chunk.symbol:
                    short = chunk.symbol.rsplit(".", 1)[-1]
                    self._symbols.append((short, short.lower(), chunk.id))
        # Also map summary chunks by rel_path stem for exact path/symbol search.
        for chunk in self._chunks:
            if chunk.is_summary:
                stem = Path(chunk.rel_path).stem
                self._symbols.append((stem, stem.lower(), chunk.id))

    def _build_dense(self) -> None:
        if self.dense_embedder is None:
            self._dense_vectors = None
            return
        try:
            vectors = self.dense_embedder.embed([c.text[:2000] for c in self._chunks])
            if isinstance(vectors, list) and len(vectors) == len(self._chunks):
                self._dense_vectors = [list(map(float, v)) for v in vectors]
            else:
                self._dense_vectors = None
        except Exception:
            self._dense_vectors = None

    def build(self) -> None:
        if self._built:
            return
        try:
            ensure_repo_map(self.work_dir)
        except Exception:
            pass
        records = load_repo_map_records(self.work_dir)
        self._build_chunks(records)
        self._build_symbol_index()
        self._build_index()
        self._build_dense()
        self._built = True

    @staticmethod
    def _make_result(chunk: Chunk, score: float, signals: dict[str, float]) -> SearchResult:
        text = chunk.text
        return SearchResult(
            rel_path=chunk.rel_path,
            symbol=chunk.symbol,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            score=score,
            signals=signals,
            text=text[:1200],
            language=chunk.language,
            token_cost=chunk.token_cost,
        )

    def _lexical_ranking(self, query: str, top_k: int = 40) -> list[int]:
        if not self._chunks:
            return []
        tokens = self._tokenize(query)
        if not tokens:
            return []
        scores: dict[int, float] = {}
        if self._backend == "kimix" and self._scorer is not None:
            try:
                scores = dict(self._scorer.score_topk(tokens, top_k=top_k))
            except Exception:
                scores = {}
        if not scores and self._fallback_bm25 is not None:
            all_scores = self._fallback_bm25.score(tokens)
            scores = dict(
                sorted(all_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            )
        return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]

    def _symbol_ranking(self, query: str, top_k: int = 40) -> list[int]:
        q = query.strip()
        if not q:
            return []
        ql = q.lower()
        scored: list[tuple[float, int, int]] = []
        for full, lower, cid in self._symbols:
            if lower == ql:
                score = 1.0
            elif lower.endswith("." + ql) or lower.startswith(ql + "."):
                score = 0.92
            elif ql in lower:
                score = 0.82
            else:
                score = fuzz.WRatio(ql, lower) / 100.0
                if score < 0.65:
                    continue
            scored.append((score, -cid, cid))
        seen: set[int] = set()
        ranked: list[int] = []
        for _score, _neg, cid in sorted(scored, reverse=True):
            if cid in seen:
                continue
            seen.add(cid)
            ranked.append(cid)
            if len(ranked) >= top_k:
                break
        return ranked

    def _git_ranking(self, top_k: int = 30) -> list[int]:
        boosts = self._git_boost_map()
        if not boosts:
            return []
        ranked_files = sorted(boosts.items(), key=lambda kv: (-kv[1], kv[0]))
        ranked: list[int] = []
        seen: set[int] = set()
        for rel, _boost in ranked_files:
            for cid in self._chunks_by_file.get(rel, [])[:6]:
                if cid not in seen:
                    seen.add(cid)
                    ranked.append(cid)
                    if len(ranked) >= top_k:
                        return ranked
        return ranked

    def _dense_ranking(self, query: str, top_k: int = 30) -> list[int]:
        if self.dense_embedder is None or not self._dense_vectors:
            return []
        try:
            q_vecs = self.dense_embedder.embed([query])
            if not q_vecs:
                return []
            q_vec = list(map(float, q_vecs[0]))
        except Exception:
            return []
        scored: list[tuple[float, int]] = []
        for cid, vec in enumerate(self._dense_vectors):
            sim = _cosine(q_vec, vec)
            if sim > 0:
                scored.append((sim, cid))
        scored.sort(key=lambda kv: (-kv[0], kv[1]))
        return [cid for _, cid in scored[:top_k]]

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        token_budget: int | None = None,
    ) -> list[SearchResult]:
        if not self._built:
            self.build()
        if not self._chunks or not query or not query.strip():
            return []
        lexical = self._lexical_ranking(query, top_k=max(limit * 4, 40))
        symbols = self._symbol_ranking(query, top_k=max(limit * 4, 40))
        git_ids = self._git_ranking(top_k=max(limit * 3, 30))
        dense_ids = self._dense_ranking(query, top_k=max(limit * 3, 30))

        rrf: dict[int, float] = {}
        signals: dict[int, dict[str, float]] = {}
        weights = {
            "lexical": 1.0,
            "symbol": 1.25,
            "git": 0.5,
            "dense": 0.8,
        }
        for name, ranked in (
            ("lexical", lexical),
            ("symbol", symbols),
            ("git", git_ids),
            ("dense", dense_ids),
        ):
            weight = weights[name]
            for rank, cid in enumerate(ranked, 1):
                if cid < 0 or cid >= len(self._chunks):
                    continue
                contribution = weight / (RRF_K + rank)
                rrf[cid] = rrf.get(cid, 0.0) + contribution
                signals.setdefault(cid, {})[name] = contribution

        if not rrf:
            return []
        results: list[SearchResult] = []
        seen_keys: set[tuple[str, str | None, int]] = set()
        remaining = token_budget if token_budget is not None else None
        for cid, score in sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0])):
            chunk = self._chunks[cid]
            key = (chunk.rel_path, chunk.symbol, chunk.start_line)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if remaining is not None:
                if chunk.token_cost > remaining:
                    continue
                remaining -= chunk.token_cost
            results.append(self._make_result(chunk, score, signals.get(cid, {})))
            if len(results) >= limit:
                break
            if remaining is not None and remaining <= 0:
                break
        return results


async def hybrid_search(
    work_dir: str | Path,
    query: str,
    *,
    limit: int = 10,
    token_budget: int | None = None,
    dense_embedder: DenseEmbedder | None = None,
    git_boost: dict[str, float] | None = None,
) -> list[SearchResult]:
    """Async/off-loop hybrid search entry point."""
    def _work() -> list[SearchResult]:
        index = HybridSearchIndex(
            work_dir,
            dense_embedder=dense_embedder,
            git_boost=git_boost,
        )
        return index.search(query, limit=limit, token_budget=token_budget)

    return await asyncio.to_thread(_work)


def hybrid_search_sync(
    work_dir: str | Path,
    query: str,
    *,
    limit: int = 10,
    token_budget: int | None = None,
    dense_embedder: DenseEmbedder | None = None,
    git_boost: dict[str, float] | None = None,
) -> list[SearchResult]:
    """Synchronous variant (call off-loop / from a worker thread)."""
    index = HybridSearchIndex(
        work_dir,
        dense_embedder=dense_embedder,
        git_boost=git_boost,
    )
    return index.search(query, limit=limit, token_budget=token_budget)
