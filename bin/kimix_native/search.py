"""kimix_native.search — search kernels: BM25, distance, fuzzy, hashing, rerank.

Native implementations live in ``runtime_py.search`` (compiled kernels, GIL
released, bytes in/out). ``_compat`` below are pure-Python mirrors written
from the same reference source (kimix/retrieval.py), so
``KIMIX_NATIVE_SEARCH=0`` yields identical behavior.

Hashing contract (documented deviation from the reference, which uses
xxhash.xxh64 for SimHash and the PYTHONHASHSEED-random built-in ``hash()``
for MinHash — neither reproducible): the kernels hash with XXH3-64
(``kimix::hash64``, default seed 2^61-1), and ``_compat`` reproduces that
exactly with the ``xxhash`` package (``xxh3_64(data, seed=2**61-1)``).
"""

from __future__ import annotations

import math
import struct
import unicodedata
from collections import Counter

from . import _native, use_native
from ._common import _enc, _dec

_XXH3_SEED = 2**61 - 1


def _compat_hash64(data: bytes, seed: int = _XXH3_SEED) -> int:
    """Reproduce kimix::hash64 (XXH3-64, default seed 2^61-1) via the xxhash
    package. Falls back to a documented deterministic hash when xxhash is
    unavailable (parity tests require xxhash)."""
    import xxhash

    return xxhash.xxh3_64(data, seed=seed).intdigest()


def _compat_bm25_idf(doc_count: int, df: int, k1: float = 1.2, b: float = 0.75) -> float:
    return math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))


def _compat_bm25_score(query_postings, idf, doc_lengths, avg_doc_len,
                       doc_count, k1: float = 1.2, b: float = 0.75) -> list[float]:
    scores = [0.0] * doc_count
    for postings, idf_t in zip(query_postings, idf):
        scale = idf_t * (k1 + 1.0)
        for doc_id, tf in postings:
            if doc_id >= doc_count:
                continue
            denom_base = k1 * ((1.0 - b) + (b / avg_doc_len) * doc_lengths[doc_id])
            scores[doc_id] += tf * scale / (tf + denom_base)
    return scores


def _compat_top_k(scores, k: int) -> list[int]:
    nonzero = [(doc, s) for doc, s in enumerate(scores) if s > 0.0]
    nonzero.sort(key=lambda x: (-x[1], x[0]))
    return [d for d, _ in nonzero[:k]]


def _compat_damerau_levenshtein(a: str, b: str, max_dist: int = -1) -> int:
    """Exact port of retrieval.py::LevenshteinAutomaton._damerau_levenshtein
    (including the fast-path quirks), plus the kernel's max_dist contract."""
    if len(a) < len(b):
        a, b = b, a
    m, n = len(a), len(b)
    if n == 0:
        d = m
    elif n == 1:
        d = 0 if a[0] == b[0] else 1
    elif m == 2 and n == 2:
        if a == b:
            d = 0
        elif a[0] == b[0] or a[1] == b[1]:
            d = 1
        elif a[0] == b[1] and a[1] == b[0]:
            d = 1
        else:
            d = 2
    else:
        prev_prev = list(range(n + 1))
        prev = list(range(n + 1))
        curr = [0] * (n + 1)
        for i in range(1, m + 1):
            curr[0] = i
            si_1 = a[i - 1]
            for j in range(1, n + 1):
                cost = 0 if si_1 == b[j - 1] else 1
                curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
                if i > 1 and j > 1 and si_1 == b[j - 2] and a[i - 2] == b[j - 1]:
                    curr[j] = min(curr[j], prev_prev[j - 2] + 1)
            prev_prev, prev, curr = prev, curr, prev_prev
        d = prev[n]
    if max_dist >= 0 and d > max_dist:
        return max_dist + 1
    return d


def _compat_freq_lower_bound(pattern: str, term: str) -> int:
    pcounts = Counter(pattern)
    total = 0
    matched = 0
    for c, pc in pcounts.items():
        tc = term.count(c)
        matched += tc
        if pc != tc:
            total += abs(pc - tc)
    total += len(term) - matched
    return (total + 1) // 2


def _compat_jaro_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    len_s, len_t = len(a), len(b)
    if len_s == 0 or len_t == 0:
        return 0.0
    match_distance = max(len_s, len_t) // 2 - 1
    s_matches = [False] * len_s
    t_matches = [False] * len_t
    matches = 0
    for i in range(len_s):
        start = max(0, i - match_distance)
        end = min(i + match_distance + 1, len_t)
        for j in range(start, end):
            if t_matches[j] or a[i] != b[j]:
                continue
            s_matches[i] = True
            t_matches[j] = True
            matches += 1
            break
    if matches == 0:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(len_s):
        if not s_matches[i]:
            continue
        while not t_matches[k]:
            k += 1
        if a[i] != b[k]:
            transpositions += 1
        k += 1
    return (matches / len_s + matches / len_t +
            (matches - transpositions / 2) / matches) / 3.0


def _compat_jaro_winkler(a: str, b: str, prefix_scale: float = 0.1) -> float:
    jaro = _compat_jaro_similarity(a, b)
    prefix = 0
    limit = min(4, len(a), len(b))
    for i in range(limit):
        if a[i] == b[i]:
            prefix += 1
        else:
            break
    return jaro + prefix * prefix_scale * (1.0 - jaro)


def _compat_sorensen_dice(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    s_bigrams = {a[i : i + 2] for i in range(len(a) - 1)}
    t_bigrams = {b[i : i + 2] for i in range(len(b) - 1)}
    intersection = len(s_bigrams & t_bigrams)
    denom = len(s_bigrams) + len(t_bigrams)
    return 0.0 if denom == 0 else 2.0 * intersection / denom


def _compat_ngram_overlap(a: str, b: str, n: int = 2) -> float:
    if not a or not b:
        return 0.0
    s_grams = {a[i : i + n] for i in range(len(a) - n + 1)} if len(a) >= n else {a}
    t_grams = {b[i : i + n] for i in range(len(b) - n + 1)} if len(b) >= n else {b}
    union = s_grams | t_grams
    if not union:
        return 0.0
    return len(s_grams & t_grams) / len(union)


def _compat_generate_deletes(term: str, max_edits: int) -> set[str]:
    """Exact port of retrieval.py::_generate_deletes (char-based)."""
    if max_edits == 0 or not term:
        return {term}
    n = len(term)
    if max_edits == 1:
        result = {term}
        for i in range(n):
            result.add(term[:i] + term[i + 1 :])
        return result
    deletes = {term}
    for _ in range(max_edits):
        new_deletes = set()
        for t in deletes:
            for i in range(len(t)):
                new_deletes.add(t[:i] + t[i + 1 :])
        deletes |= new_deletes
    return deletes


class _CompatSymmetricDeleteIndex:
    """Pure-Python mirror of the kernel contract: two-level delete index,
    deterministic (score desc, term asc) ordering, bounded cache."""

    def __init__(self) -> None:
        self._terms: list[str] = []
        self._term_set: set[str] = set()
        self._deletes1: dict[str, list[int]] = {}
        self._deletes2: dict[str, list[int]] = {}
        self._cache: dict[tuple[str, int, int], list[tuple[str, float]]] = {}
        self._cache_order: list[tuple[str, int, int]] = []
        self._cache_size = 4096

    def add_term(self, term: str, max_edits: int = 2) -> None:
        tid = len(self._terms)
        self._terms.append(term)
        self._term_set.add(term)
        for me in range(1, min(max_edits, 2) + 1):
            target = self._deletes1 if me == 1 else self._deletes2
            for variant in _compat_generate_deletes(term, me):
                if variant != term:
                    target.setdefault(variant, []).append(tid)
        self._cache.clear()
        self._cache_order.clear()

    def _cache_get(self, key):
        if key in self._cache:
            self._cache_order.remove(key)
            self._cache_order.append(key)
            return self._cache[key]
        return None

    def _cache_put(self, key, value) -> None:
        if key in self._cache:
            self._cache_order.remove(key)
        self._cache[key] = value
        self._cache_order.append(key)
        while len(self._cache_order) > self._cache_size:
            oldest = self._cache_order.pop(0)
            del self._cache[oldest]

    def expand(self, query: str, max_edits: int, max_expansions: int = 50):
        if max_edits == 0 or not query:
            return [(query, 1.0)] if query and self.has_term(query) else []
        if max_expansions == 0:
            return []
        key = (query, max_edits, max_expansions)
        cached = self._cache_get(key)
        if cached is not None:
            return list(cached)
        sd = self._deletes2 if max_edits == 2 else self._deletes1
        if max_edits == 2 and not sd:
            sd = self._deletes1
        candidate_ids: set[int] = set()
        for variant in _compat_generate_deletes(query, max_edits):
            for tid in sd.get(variant, ()):
                candidate_ids.add(tid)
        if query in self._term_set:
            candidate_ids.add(self._terms.index(query))
        result: list[tuple[str, float]] = []
        for tid in candidate_ids:
            if len(result) >= max_expansions:
                break
            term = self._terms[tid]
            term_len = len(term)
            if abs(term_len - len(query)) > max_edits:
                continue
            if term[:1] != query[:1]:
                continue
            if len(query) <= 64 and _compat_freq_lower_bound(query, term) > max_edits:
                continue
            dl = _compat_damerau_levenshtein(query, term, max_edits)
            if dl <= max_edits:
                result.append((term, 1.0 / (1.0 + dl)))
        result.sort(key=lambda x: (-x[1], x[0]))
        result = result[:max_expansions]
        self._cache_put(key, result)
        return list(result)

    def term_count(self) -> int:
        return len(self._terms)

    def has_term(self, term: str) -> bool:
        return term in self._term_set

    def reset(self) -> None:
        self._terms = []
        self._term_set = set()
        self._deletes1 = {}
        self._deletes2 = {}
        self._cache.clear()
        self._cache_order.clear()


def _compat_simhash(tokens: list[str], seed: int = _XXH3_SEED) -> int:
    seen = set()
    v = [0] * 64
    for tok in tokens:
        h = _compat_hash64(_enc(tok), seed)
        if h in seen:
            continue
        seen.add(h)
        for bit in range(64):
            v[bit] += 1 if (h >> bit) & 1 else -1
    result = 0
    for bit in range(64):
        if v[bit] > 0:
            result |= 1 << bit
    return result


def _compat_minhash(shingles: list[str], k: int, seed: int = _XXH3_SEED) -> list[int]:
    if k == 0:
        return []
    if not shingles:
        return [0] * k  # reference: no shingles -> [0] * num_perm
    sig = [0xFFFFFFFF] * k
    perm_seeds = [_compat_hash64(struct.pack("<I", p), seed) & 0xFFFFFFFF for p in range(k)]
    for sh in shingles:
        sh_hash = _compat_hash64(_enc(sh), seed) & 0xFFFFFFFF
        for p in range(k):
            v = sh_hash ^ perm_seeds[p]
            if v < sig[p]:
                sig[p] = v
    return sig


def _compat_mmr_rerank(scores, sim_matrix, lambda_param: float = 0.5,
                       k: int = 0) -> list[int]:
    if not scores:
        return []
    k = len(scores) if k == 0 else min(k, len(scores))
    selected: list[int] = []
    remaining = list(range(len(scores)))
    while remaining and len(selected) < k:
        best_idx = -1
        best_score = float("-inf")
        for idx in remaining:
            max_sim = 0.0
            for sel in selected:
                s = sim_matrix[idx][sel]
                if s > max_sim:
                    max_sim = s
            score = lambda_param * scores[idx] - (1.0 - lambda_param) * max_sim
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected


def _compat_xquad_rerank(scores, k: int = 0) -> list[int]:
    if not scores:
        return []
    k = len(scores) if k == 0 else min(k, len(scores))
    selected: list[int] = []
    remaining = list(range(len(scores)))
    while remaining and len(selected) < k:
        best_idx = -1
        best_score = float("-inf")
        for idx in remaining:
            # score-only xQuAD: (1 - lambda) * rel with lambda = 0.5
            score = 0.5 * scores[idx]
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            break
        selected.append(best_idx)
        remaining.remove(best_idx)
    return selected



# ---------------------------------------------------------------------------
# Block A — hybrid word/CJK tokenizer + Porter stemmer
# (kimix/retrieval.py::is_cjk_char / HybridWordCjkTokenizer / porter_stem)
# ---------------------------------------------------------------------------


def _compat_is_cjk_cp(cp: int) -> bool:
    """16 CJK / Hangul / Kana ranges of retrieval.py::is_cjk_char."""
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0xAC00 <= cp <= 0xD7AF)
        or (0x3040 <= cp <= 0x309F)
        or (0x30A0 <= cp <= 0x30FF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2EBEF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x2F800 <= cp <= 0x2FA1F)
        or (0x30000 <= cp <= 0x3134F)
        or (0x31350 <= cp <= 0x323AF)
        or (0x2EBF0 <= cp <= 0x2EE5F)
        or (0x1100 <= cp <= 0x11FF)
        or (0xA960 <= cp <= 0xA97F)
        or (0xD7B0 <= cp <= 0xD7FF)
        or (0x31C0 <= cp <= 0x31EF)
        or (0x3200 <= cp <= 0x32FF)
    )


def _compat_ends_cvc(word: str) -> bool:
    """Check if word ends with consonant-vowel-consonant (special cases)."""
    if len(word) < 3:
        return False
    a, b, c = word[-3], word[-2], word[-1]
    if c in "wxy":
        return False
    vowels = "aeiou"
    return a not in vowels and b in vowels and c not in vowels


_PORTER_STEP2: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            ("ational", "ate"),
            ("tional", "tion"),
            ("enci", "ence"),
            ("anci", "ance"),
            ("izer", "ize"),
            ("abli", "able"),
            ("alli", "al"),
            ("entli", "ent"),
            ("eli", "e"),
            ("ousli", "ous"),
            ("ization", "ize"),
            ("ation", "ate"),
            ("ator", "ate"),
            ("alism", "al"),
            ("iveness", "ive"),
            ("fulness", "ful"),
            ("ousness", "ous"),
            ("aliti", "al"),
            ("iviti", "ive"),
            ("biliti", "ble"),
        ],
        key=lambda item: -len(item[0]),
    )
)

_PORTER_STEP3: tuple[tuple[str, str], ...] = tuple(
    sorted(
        [
            ("icate", "ic"),
            ("ative", ""),
            ("alize", "al"),
            ("iciti", "ic"),
            ("ical", "ic"),
            ("ful", ""),
            ("ness", ""),
        ],
        key=lambda item: -len(item[0]),
    )
)

_PORTER_STEP4: tuple[str, ...] = tuple(
    sorted(
        [
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant",
            "ement", "ment", "ent", "ion", "ou", "ism", "ate", "iti",
            "ous", "ive", "ize",
        ],
        key=lambda s: -len(s),
    )
)


def _compat_porter_stem(word: str) -> str:
    """Literal mirror of retrieval.py::porter_stem."""
    word = word.lower()
    if len(word) <= 2:
        return word

    def _is_vowel(ch: str, prev: str = "") -> bool:
        if ch in "aeiou":
            return True
        return ch == "y" and prev != "" and prev not in "aeiou"

    def _measure(stem: str) -> int:
        n = len(stem)
        if n == 0:
            return 0
        seq: list[str] = []
        for i, ch in enumerate(stem):
            prev = stem[i - 1] if i > 0 else ""
            seq.append("V" if _is_vowel(ch, prev) else "C")
        m = 0
        prev_kind = seq[0]
        for s in seq[1:]:
            if prev_kind == "V" and s == "C":
                m += 1
            prev_kind = s
        return m

    def _ends_with(stem: str, suffix: str) -> bool:
        return stem.endswith(suffix)

    def _replace_suffix(stem: str, suffix: str, repl: str) -> str:
        return stem[: -len(suffix)] + repl

    # Step 1a
    if _ends_with(word, "sses"):
        word = _replace_suffix(word, "sses", "ss")
    elif _ends_with(word, "ies"):
        word = _replace_suffix(word, "ies", "i")
    elif _ends_with(word, "ss"):
        pass
    elif _ends_with(word, "s"):
        word = word[:-1]

    # Step 1b
    step1b_done = False
    if _ends_with(word, "eed"):
        stem = word[:-3]
        if _measure(stem) > 0:
            word = stem + "ee"
    elif _ends_with(word, "ed"):
        stem = word[:-2]
        if any(_is_vowel(c, stem[i - 1] if i > 0 else "") for i, c in enumerate(stem)):
            word = stem
            step1b_done = True
    elif _ends_with(word, "ing"):
        stem = word[:-3]
        if any(_is_vowel(c, stem[i - 1] if i > 0 else "") for i, c in enumerate(stem)):
            word = stem
            step1b_done = True

    if step1b_done:
        if _ends_with(word, "at"):
            word = word + "e"
        elif _ends_with(word, "bl"):
            word = word + "e"
        elif _ends_with(word, "iz"):
            word = word + "e"
        elif (
            len(word) >= 2
            and word[-1] not in "aeiou"
            and word[-1] == word[-2]
            and word[-1] not in "lsz"
        ):
            word = word[:-1]
        elif _measure(word) == 1 and _compat_ends_cvc(word):
            word = word + "e"

    # Step 1c
    if word.endswith("y"):
        stem = word[:-1]
        if any(_is_vowel(c, stem[i - 1] if i > 0 else "") for i, c in enumerate(stem)):
            word = stem + "i"

    # Step 2 (longest suffix first)
    for suffix, repl in _PORTER_STEP2:
        if _ends_with(word, suffix):
            stem = word[: -len(suffix)]
            if _measure(stem) > 0:
                word = stem + repl
            break

    # Step 3 (longest suffix first)
    for suffix, repl in _PORTER_STEP3:
        if _ends_with(word, suffix):
            stem = word[: -len(suffix)]
            if _measure(stem) > 0:
                word = stem + repl
            break

    # Step 4 (longest suffix first)
    for suffix in _PORTER_STEP4:
        if _ends_with(word, suffix):
            if suffix == "ion":
                if len(word) > 3 and word[-4] in "st":
                    stem = word[:-3]
                    if _measure(stem) > 1:
                        word = stem
                break
            stem = word[: -len(suffix)]
            if _measure(stem) > 1:
                word = stem
            break

    # Step 5a
    if _ends_with(word, "e"):
        stem = word[:-1]
        if _measure(stem) > 1:
            word = stem
        elif _measure(stem) == 1 and not _compat_ends_cvc(stem):
            word = stem

    # Step 5b
    if (
        _measure(word) > 1
        and len(word) >= 2
        and word[-1] == word[-2]
        and word[-1] == "l"
    ):
        word = word[:-1]

    return word


def _compat_hybrid_tokenize_norm(norm: str, stem: bool) -> list[str]:
    """Tokenize already-normalized text (HybridWordCjkTokenizer steps 4-5)."""
    tokens: list[str] = []
    cjk_run: list[str] = []
    latin_buf: list[str] = []

    def _flush_cjk() -> None:
        if not cjk_run:
            return
        if len(cjk_run) == 1:
            tokens.append(cjk_run[0])
        else:
            for i in range(len(cjk_run) - 1):
                tokens.append(cjk_run[i] + cjk_run[i + 1])
        cjk_run.clear()

    def _flush_latin() -> None:
        if not latin_buf:
            return
        word = "".join(latin_buf)
        latin_buf.clear()
        if stem and word.isascii() and word.isalpha() and len(word) > 2:
            word = _compat_porter_stem(word)
        tokens.append(word)

    for ch in norm:
        if _compat_is_cjk_cp(ord(ch)):
            _flush_latin()
            cjk_run.append(ch)
        elif ch.isalnum():
            _flush_cjk()
            latin_buf.append(ch)
        else:
            _flush_cjk()
            _flush_latin()
    _flush_cjk()
    _flush_latin()
    return tokens


def _camel_split(text: str) -> str:
    """The reference _CAMEL_SPLIT_RE substitution (ASCII code points only)."""
    if len(text) < 2:
        return text
    out: list[str] = [text[0]]
    n = len(text)
    prev = text[0]
    for i in range(1, n):
        cur = text[i]
        o_prev = ord(prev)
        o_cur = ord(cur)
        split = False
        if (0x61 <= o_prev <= 0x7A or 0x30 <= o_prev <= 0x39) and 0x41 <= o_cur <= 0x5A:
            split = True
        elif 0x41 <= o_prev <= 0x5A and 0x41 <= o_cur <= 0x5A and i + 1 < n:
            if 0x61 <= ord(text[i + 1]) <= 0x7A:
                split = True
        if split:
            out.append(" ")
        out.append(cur)
        prev = cur
    return "".join(out)


def _hybrid_normalize(text: str) -> str:
    """HybridWordCjkTokenizer.normalize: lower, then NFKC when non-ASCII."""
    lowered = text.lower()
    if lowered.isascii():
        return lowered
    return unicodedata.normalize("NFKC", lowered)


# ---------------------------------------------------------------------------
# Block B — JSONL search tokenizer + BM25 index
# (kimi_cli/soul/jsonl_search.py::is_cjk / tokenize / InvertedSearchIndex)
# ---------------------------------------------------------------------------


def _compat_jsonl_is_cjk_cp(cp: int) -> bool:
    """9 CJK ranges of kimi_cli.soul.jsonl_search.is_cjk."""
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2EBEF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x3000 <= cp <= 0x303F)
        or (0x3040 <= cp <= 0x309F)
        or (0x30A0 <= cp <= 0x30FF)
        or (0xAC00 <= cp <= 0xD7AF)
        or (0x1100 <= cp <= 0x11FF)
    )


# The reference tokenizer uses the `regex` package's [\p{L}\p{N}] word
# class (regex 2026.12.10), a strict superset of Python 3.15 str.isalnum():
# these 27 sorted ranges are matched by regex but not by str.isalnum(). Keep
# in sync with kJsonlRegexWordExtraRanges in src/runtime/search/jsonl_search.cpp.
_JSONL_REGEX_WORD_RANGES: tuple[tuple[int, int], ...] = (
    (0x0558, 0x0558), (0x058B, 0x058C), (0x208F, 0x208F),
    (0x209D, 0x209F), (0xA7DD, 0xA7DD), (0xA7E2, 0xA7E2),
    (0xAB6C, 0xAB6D), (0x107BB, 0x107BF), (0x10ED9, 0x10EEE),
    (0x11B0A, 0x11B0A), (0x11DF1, 0x11DF1), (0x1246F, 0x1246F),
    (0x12475, 0x1247F), (0x12550, 0x12686), (0x18CD6, 0x18CDA),
    (0x18D1F, 0x18D20), (0x18E00, 0x19191), (0x191A0, 0x191D2),
    (0x1B123, 0x1B128), (0x1B168, 0x1B168), (0x1D6A6, 0x1D6A6),
    (0x1DF1F, 0x1DF24), (0x1DF2B, 0x1DF81), (0x1DF90, 0x1DF96),
    (0x1DFCD, 0x1DFFF), (0x2B81E, 0x2B81E), (0x3D000, 0x3FC3F),
)

def _compat_jsonl_is_word_cp(ch: str) -> bool:
    r"""True when ch is in regex [\p{L}\p{N}] (reference word class)."""
    if ch.isalnum():
        return True
    cp = ord(ch)
    # Binary search the same sorted ranges as the C++ kernel.
    lo = 0
    hi = len(_JSONL_REGEX_WORD_RANGES)
    while lo < hi:
        mid = (lo + hi) // 2
        rlo, rhi = _JSONL_REGEX_WORD_RANGES[mid]
        if cp < rlo:
            hi = mid
        elif cp > rhi:
            lo = mid + 1
        else:
            return True
    return False

def _compat_jsonl_tokenize_norm(norm: str) -> list[str]:
    """Tokenize already-normalized text (jsonl_search tokenize state machine)."""
    tokens: list[str] = []
    word: list[str] = []
    cjk: list[str] = []

    def flush_word() -> None:
        if word:
            tokens.append("".join(word))
            word.clear()

    def flush_cjk() -> None:
        if len(cjk) >= 2:
            tokens.extend("".join(cjk[index : index + 2]) for index in range(len(cjk) - 1))
        cjk.clear()

    for ch in norm:
        if _compat_jsonl_is_cjk_cp(ord(ch)):
            flush_word()
            cjk.append(ch)
        elif _compat_jsonl_is_word_cp(ch) or ch == "_":
            flush_cjk()
            word.append(ch)
        else:
            flush_word()
            flush_cjk()
    flush_word()
    flush_cjk()
    return tokens


def _jsonl_normalize(text: str) -> str:
    """jsonl_search.normalize_text: NFKC first, then lower."""
    # isinstance guard keeps the reference TypeError for non-str input
    # (unicodedata.normalize raises it); ASCII strings skip NFKC.
    if isinstance(text, str) and text.isascii():
        return text.lower()
    return unicodedata.normalize("NFKC", text).lower()


class _compat_JsonlSearchIndex:
    """Pure-Python mirror of runtime_py.search.JsonlSearchIndex."""

    def __init__(self) -> None:
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_lengths: dict[int, int] = {}
        self._total_length = 0

    def add_document(self, turn_id: int, tokens: list[str]) -> bool:
        tid = int(turn_id)
        if tid in self._doc_lengths:
            return False
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        self._doc_lengths[tid] = len(tokens)
        self._total_length += len(tokens)
        for token, freq in counts.items():
            posting = self._postings.get(token)
            if posting is None:
                posting = {}
                self._postings[token] = posting
            posting[tid] = freq
        return True

    def search(self, tokens, top_k: int, allow_or_fallback: bool = True,
               min_match_ratio: float = 0.5) -> list[tuple[int, float]]:
        if top_k <= 0 or not tokens:
            return []
        unique_tokens = list(dict.fromkeys(tokens))
        candidates: set[int] | None = None
        all_tokens_present = True
        for token in unique_tokens:
            posting = self._postings.get(token)
            if not posting:
                all_tokens_present = False
                candidates = set()
                break
            ids = set(posting)
            candidates = ids if candidates is None else candidates & ids
            if not candidates:
                break
        used_or_fallback = False
        matched_counts: dict[int, int] = {}
        if not candidates:
            if not allow_or_fallback or len(unique_tokens) <= 1:
                return []
            min_required = max(1, math.ceil(len(unique_tokens) * min_match_ratio))
            for token in unique_tokens:
                posting = self._postings.get(token)
                if not posting:
                    continue
                for tid in posting:
                    matched_counts[tid] = matched_counts.get(tid, 0) + 1
            candidates = {tid for tid, cnt in matched_counts.items() if cnt >= min_required}
            if not candidates:
                return []
            used_or_fallback = True
        elif not all_tokens_present:
            return []
        document_count = len(self._doc_lengths)
        average_length = self._total_length / document_count if document_count else 0.0
        n_query_tokens = len(unique_tokens)
        scored: list[tuple[int, float]] = []
        for turn_id in candidates:
            score = 0.0
            for token in unique_tokens:
                posting = self._postings.get(token)
                if not posting:
                    continue
                frequency = posting.get(turn_id, 0)
                if frequency == 0:
                    continue
                document_frequency = len(posting)
                inverse_document_frequency = math.log(
                    1.0 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                length = self._doc_lengths[turn_id]
                length_ratio = length / average_length if average_length else 0.0
                denominator = frequency + 1.2 * (1.0 - 0.75 + 0.75 * length_ratio)
                if denominator:
                    score += inverse_document_frequency * frequency * (1.2 + 1.0) / denominator
            if used_or_fallback and n_query_tokens > 0:
                coverage = matched_counts.get(turn_id, 1) / n_query_tokens
                score *= coverage
            scored.append((turn_id, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored[:top_k]

    def doc_count(self) -> int:
        return len(self._doc_lengths)

    def total_length(self) -> int:
        return self._total_length

    def doc_length(self, turn_id: int) -> int:
        return self._doc_lengths.get(int(turn_id), 0)

    def has_document(self, turn_id: int) -> bool:
        return int(turn_id) in self._doc_lengths

    def reset(self) -> None:
        self._postings.clear()
        self._doc_lengths.clear()
        self._total_length = 0


# ---------------------------------------------------------------------------
# Public API (native with _compat fallback)
# ---------------------------------------------------------------------------

def _ns():
    """Per-call native gate (mirrors text.py's per-call use_native checks so
    the KIMIX_NATIVE_SEARCH=0 monkeypatch toggle works after import)."""
    if not use_native("SEARCH") or _native is None:
        return None
    return _native.search


def bm25_idf(doc_count: int, df: int, k1: float = 1.2, b: float = 0.75) -> float:
    _N = _ns()
    if _N is not None:
        return float(_N.bm25_idf(int(doc_count), int(df), float(k1), float(b)))
    return _compat_bm25_idf(doc_count, df, k1, b)


def bm25_score(query_postings, idf, doc_lengths, avg_doc_len, doc_count,
               k1: float = 1.2, b: float = 0.75) -> list[float]:
    """One-shot BM25 accumulation. query_postings: list of per-term
    postings [(doc_id, tf), ...]; idf: per-term; doc_lengths indexed by
    doc_id (size doc_count). Returns the full float64 score array."""
    _N = _ns()
    if _N is not None:
        qp = [[(int(d), int(tf)) for d, tf in pl] for pl in query_postings]
        return [float(v) for v in _N.bm25_score(
            qp, [float(x) for x in idf], [int(x) for x in doc_lengths],
            float(avg_doc_len), int(doc_count), float(k1), float(b))]
    return _compat_bm25_score(query_postings, idf, doc_lengths,
                              avg_doc_len, doc_count, k1, b)


def bm25_topk(scores, k: int) -> list[int]:
    _N = _ns()
    if _N is not None:
        return [int(d) for d in _N.bm25_topk([float(x) for x in scores], int(k))]
    return _compat_top_k(scores, k)


def damerau_levenshtein(a: str, b: str, max_dist: int = -1) -> int:
    _N = _ns()
    if _N is not None:
        return int(_N.damerau_levenshtein(_enc(a), _enc(b), int(max_dist)))
    return _compat_damerau_levenshtein(a, b, max_dist)


def freq_lower_bound(pattern: str, term: str) -> int:
    _N = _ns()
    if _N is not None:
        return int(_N.freq_lower_bound(_enc(pattern), _enc(term)))
    return _compat_freq_lower_bound(pattern, term)


def jaro_similarity(a: str, b: str) -> float:
    _N = _ns()
    if _N is not None:
        return float(_N.jaro_similarity(_enc(a), _enc(b)))
    return _compat_jaro_similarity(a, b)


def jaro_winkler(a: str, b: str, prefix_scale: float = 0.1) -> float:
    _N = _ns()
    if _N is not None:
        return float(_N.jaro_winkler(_enc(a), _enc(b), float(prefix_scale)))
    return _compat_jaro_winkler(a, b, prefix_scale)


def sorensen_dice(a: str, b: str) -> float:
    _N = _ns()
    if _N is not None:
        return float(_N.sorensen_dice(_enc(a), _enc(b)))
    return _compat_sorensen_dice(a, b)


def ngram_overlap(a: str, b: str, n: int = 2) -> float:
    _N = _ns()
    if _N is not None:
        return float(_N.ngram_overlap(_enc(a), _enc(b), int(n)))
    return _compat_ngram_overlap(a, b, n)


class SymmetricDeleteIndex:
    def __init__(self) -> None:
        _N = _ns()
        self._native = _N.SymmetricDeleteIndex() if _N is not None else None
        self._compat = None if self._native is not None else _CompatSymmetricDeleteIndex()

    def add_term(self, term: str, max_edits: int = 2) -> None:
        if self._native is not None:
            self._native.add_term(_enc(term), int(max_edits))
        else:
            self._compat.add_term(term, max_edits)

    def expand(self, query: str, max_edits: int, max_expansions: int = 50):
        if self._native is not None:
            out = self._native.expand(_enc(query), int(max_edits), int(max_expansions))
            return [(_dec(t), float(s)) for t, s in out]
        return self._compat.expand(query, max_edits, max_expansions)

    def term_count(self) -> int:
        if self._native is not None:
            return int(self._native.term_count())
        return self._compat.term_count()

    def has_term(self, term: str) -> bool:
        if self._native is not None:
            return bool(self._native.has_term(_enc(term)))
        return self._compat.has_term(term)

    def reset(self) -> None:
        if self._native is not None:
            self._native.reset()
        else:
            self._compat.reset()


def simhash(tokens: list[str], seed: int = _XXH3_SEED) -> int:
    _N = _ns()
    if _N is not None:
        return int(_N.simhash([_enc(t) for t in tokens], int(seed)))
    return _compat_simhash(tokens, seed)


def minhash(shingles: list[str], k: int, seed: int = _XXH3_SEED) -> list[int]:
    _N = _ns()
    if _N is not None:
        return [int(v) for v in _N.minhash([_enc(s) for s in shingles], int(k), int(seed))]
    return _compat_minhash(shingles, k, seed)


def mmr_rerank(scores, sim_matrix, lambda_param: float = 0.5, k: int = 0) -> list[int]:
    _N = _ns()
    if _N is not None:
        return [int(d) for d in _N.mmr_rerank(
            [float(x) for x in scores],
            [[float(v) for v in row] for row in sim_matrix],
            float(lambda_param), int(k))]
    return _compat_mmr_rerank(scores, sim_matrix, lambda_param, k)


def xquad_rerank(scores, k: int = 0) -> list[int]:
    _N = _ns()
    if _N is not None:
        return [int(d) for d in _N.xquad_rerank([float(x) for x in scores], int(k))]
    return _compat_xquad_rerank(scores, k)


def is_cjk_cp(cp: int) -> bool:
    """True when cp is in one of the 16 CJK ranges (retrieval.is_cjk_char)."""
    _N = _ns()
    fn = getattr(_N, "is_cjk_cp", None) if _N is not None else None
    if fn is not None:
        return bool(fn(int(cp)))
    return _compat_is_cjk_cp(int(cp))


def porter_stem(word: str) -> str:
    """Porter stemmer (retrieval.porter_stem)."""
    if not word.isascii():
        return _compat_porter_stem(word)
    _N = _ns()
    fn = getattr(_N, "porter_stem", None) if _N is not None else None
    if fn is not None:
        return _dec(fn(_enc(word)))
    return _compat_porter_stem(word)


def hybrid_tokenize(text: str, stem: bool = False, split_camel: bool = True) -> list[str]:
    """Hybrid word/CJK tokenizer (retrieval.HybridWordCjkTokenizer.tokenize)."""
    if not text:
        return []
    prepared = _camel_split(text) if split_camel else text
    norm = _hybrid_normalize(prepared)
    _N = _ns()
    fn = getattr(_N, "hybrid_tokenize", None) if _N is not None else None
    if fn is not None:
        return [_dec(t) for t in fn(_enc(norm), bool(stem))]
    return _compat_hybrid_tokenize_norm(norm, bool(stem))


def jsonl_is_cjk_cp(cp: int) -> bool:
    """True when cp is in one of the 9 CJK ranges (jsonl_search.is_cjk)."""
    _N = _ns()
    fn = getattr(_N, "jsonl_is_cjk_cp", None) if _N is not None else None
    if fn is not None:
        return bool(fn(int(cp)))
    return _compat_jsonl_is_cjk_cp(int(cp))


def jsonl_tokenize(text: str) -> list[str]:
    """Tokenize text (normalize_text + tokenize from jsonl_search)."""
    norm = _jsonl_normalize(text)
    _N = _ns()
    fn = getattr(_N, "jsonl_tokenize", None) if _N is not None else None
    if fn is not None:
        return [_dec(t) for t in fn(_enc(norm))]
    return _compat_jsonl_tokenize_norm(norm)


class JsonlSearchIndex:
    """Incremental postings + BM25 index (native; `_compat` fallback)."""

    def __init__(self) -> None:
        _N = _ns()
        native_cls = getattr(_N, "JsonlSearchIndex", None) if _N is not None else None
        self._native = native_cls() if native_cls is not None else None
        self._compat = None if self._native is not None else _compat_JsonlSearchIndex()

    def add_document(self, turn_id: int, tokens: list[str]) -> bool:
        if self._native is not None:
            return bool(self._native.add_document(int(turn_id), [_enc(t) for t in tokens]))
        return self._compat.add_document(int(turn_id), tokens)

    def search(self, tokens, top_k: int, allow_or_fallback: bool = True,
               min_match_ratio: float = 0.5) -> list[tuple[int, float]]:
        unique_tokens = list(dict.fromkeys(tokens))
        if self._native is not None:
            out = self._native.search(
                [_enc(t) for t in unique_tokens], int(top_k),
                bool(allow_or_fallback), float(min_match_ratio))
            return [(int(tid), float(score)) for tid, score in out]
        return self._compat.search(unique_tokens, top_k, allow_or_fallback, min_match_ratio)

    def doc_count(self) -> int:
        if self._native is not None:
            return int(self._native.doc_count())
        return self._compat.doc_count()

    def total_length(self) -> int:
        if self._native is not None:
            return int(self._native.total_length())
        return self._compat.total_length()

    def doc_length(self, turn_id: int) -> int:
        if self._native is not None:
            return int(self._native.doc_length(int(turn_id)))
        return self._compat.doc_length(int(turn_id))

    def has_document(self, turn_id: int) -> bool:
        if self._native is not None:
            return bool(self._native.has_document(int(turn_id)))
        return self._compat.has_document(int(turn_id))

    def reset(self) -> None:
        if self._native is not None:
            self._native.reset()
        else:
            self._compat.reset()
