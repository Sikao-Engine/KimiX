"""Relevance-based context allocation (Phase 3 §2.5).

Given candidate snippets/outlines/files with ``(relevance_score, token_cost,
already_in_context)`` and a token budget, greedily selects the highest
value-per-token candidates with MMR diversity deduplication and automatic
downgrade from full body → symbol outline when the remaining budget is tight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import regex as re

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(slots=True)
class Candidate:
    """One allocatable context candidate."""

    id: str
    relevance_score: float
    token_cost: int
    already_in_context: bool = False
    full_text: str = ""
    outline_text: str | None = None
    outline_token_cost: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class AllocatedItem:
    """A selected candidate (possibly downgraded to its outline)."""

    id: str
    relevance_score: float
    token_cost: int
    value_per_token: float
    text: str
    downgraded: bool = False
    mmr_similarity: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _token_set(text: str) -> set[str]:
    if not text:
        return set()
    return {t.lower() for t in _TOKEN_RE.findall(text)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = len(a | b)
    if union == 0:
        return 0.0
    return len(a & b) / union


def _candidate_tokens(candidate: Candidate) -> set[str]:
    text = candidate.full_text or candidate.outline_text or candidate.id
    return _token_set(text)


def allocate_context(
    candidates: list[Candidate],
    token_budget: int,
    *,
    lambda_diversity: float = 0.5,
    allow_downgrade: bool = True,
    dedup_threshold: float = 0.92,
) -> list[AllocatedItem]:
    """Allocate *candidates* within *token_budget*.

    * ``already_in_context`` candidates are skipped (they consume no budget —
      the caller already has them in the prompt).
    * Selection is greedy by ``relevance / token_cost`` adjusted by an MMR
      diversity penalty against already-selected items.
    * Near-duplicates (Jaccard similarity >= ``dedup_threshold``) are dropped.
    * When a full body does not fit the remaining budget, the allocator tries
      the candidate's outline (``outline_text`` / ``outline_token_cost``) so a
      compact structural view still lands in context.
    """
    if token_budget <= 0 or not candidates:
        return []
    remaining = token_budget
    selected: list[AllocatedItem] = []
    selected_tokens: list[set[str]] = []
    pool = [c for c in candidates if not c.already_in_context and c.token_cost >= 0]
    skipped: set[int] = set()

    def _score(c: Candidate, cost: int, max_sim: float) -> float:
        if cost <= 0:
            cost = 1
        relevance = max(0.0, float(c.relevance_score))
        diversity_factor = 1.0 - (1.0 - lambda_diversity) * max_sim
        return (relevance * diversity_factor) / cost

    while pool and remaining > 0:
        best: tuple[float, int, str, float] | None = None
        best_index = -1
        for idx, cand in enumerate(pool):
            if idx in skipped:
                continue
            tokens = _candidate_tokens(cand)
            max_sim = 0.0
            for sel_tokens in selected_tokens:
                sim = _jaccard(tokens, sel_tokens)
                if sim > max_sim:
                    max_sim = sim
            if max_sim >= dedup_threshold:
                skipped.add(idx)
                continue
            cost = cand.token_cost if cand.token_cost > 0 else 1
            score = _score(cand, cost, max_sim)
            # Tie-break: higher relevance then lexicographic id for determinism.
            candidate_key = (score, cand.relevance_score, cand.id)
            if best is None or candidate_key > best[:3]:
                best = (
                    score,
                    cand.relevance_score,
                    cand.id,
                    max_sim,
                )
                best_index = idx
        if best is None or best_index < 0:
            break
        cand = pool[best_index]
        skipped.add(best_index)
        tokens = _candidate_tokens(cand)
        max_sim = best[3]
        cost = cand.token_cost
        text = cand.full_text
        downgraded = False
        if cost > remaining:
            if allow_downgrade and cand.outline_text is not None:
                outline_cost = (
                    cand.outline_token_cost
                    if cand.outline_token_cost is not None
                    else max(1, len(cand.outline_text) // 4)
                )
                if outline_cost <= remaining and outline_cost > 0:
                    cost = outline_cost
                    text = cand.outline_text
                    downgraded = True
                else:
                    continue
            else:
                continue
        if cost < 0 or cost > remaining:
            continue
        value = (max(0.0, cand.relevance_score) / max(cost, 1))
        remaining -= cost
        selected.append(
            AllocatedItem(
                id=cand.id,
                relevance_score=cand.relevance_score,
                token_cost=cost,
                value_per_token=value,
                text=text,
                downgraded=downgraded,
                mmr_similarity=max_sim,
                metadata=dict(cand.metadata),
            )
        )
        selected_tokens.append(tokens)
    return selected
