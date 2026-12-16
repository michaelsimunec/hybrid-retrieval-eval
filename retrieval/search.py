"""Search over the store: keyword, vector, or both fused by weighted reciprocal rank fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .pairing import Pair
from .store import Store
from .textutil import keyword_tokens, normalise

RRF_K = 60            # the constant from the original reciprocal rank fusion paper
MODES = ("keyword", "vector", "hybrid")


@dataclass(frozen=True)
class SearchOptions:
    mode: str = "hybrid"
    k: int = 4
    candidates: int = 30               # how many each leg keeps before fusion
    keyword_weight: float = 1.0        # 1.0 is plain RRF; lower leans on the vector leg
    recency_half_life: float | None = None  # recency decay: score times 0.5 ** (age / half life)
    window_days: float | None = None   # only pairs replied within this long before `before`
    column_weights: tuple[float, float] = (1.0, 0.5)   # BM25 weights for situation and context
    max_query_words: int = 16


@dataclass(frozen=True)
class Hit:
    pair: Pair
    score: float
    vector_rank: int | None            # 1-based, None when the vector leg did not find it
    keyword_rank: int | None


Reranker = Callable[[str, list[Hit]], list[Hit]]


def build_match(query_text: str, max_words: int = 16) -> str | None:
    """An FTS5 MATCH string: de-duplicated tokens minus the stop list, each quoted, OR-joined."""
    tokens = keyword_tokens(query_text, max_words)
    return " OR ".join(f'"{t}"' for t in tokens) if tokens else None


def search(store: Store, query_vec: list[float] | None, query_text: str, opts: SearchOptions = SearchOptions(),
          before: float | None = None, skip_conversation: str | None = None) -> list[Hit]:
    """The best `k` pairs for a query, each with its ranks and score.

    Only pairs replied before `before` are visible, so a replay cannot see the future, and the conversation
    being answered is never returned. Each leg over-fetches twice what it needs because the excluded
    conversation is dropped afterwards. Replies with identical text show once.
    """
    if opts.mode not in MODES:
        raise ValueError(f"unknown mode {opts.mode!r}; choose one of {', '.join(MODES)}")
    since = before - opts.window_days * 86400 if opts.window_days is not None and before is not None else None
    fetch = opts.candidates * 2

    def keep(pairs: list[Pair]) -> list[Pair]:
        return [p for p in pairs if p.conv != skip_conversation][:opts.candidates]

    vector_ranks: dict[str, int] = {}
    keyword_ranks: dict[str, int] = {}
    pairs_by_id: dict[str, Pair] = {}
    if opts.mode in ("vector", "hybrid") and query_vec is not None:
        found = store.vector_candidates(query_vec, fetch, before, since)
        for rank, p in enumerate(keep([p for p, _ in found]), 1):
            vector_ranks[p.id] = rank
            pairs_by_id[p.id] = p
    match = build_match(query_text, opts.max_query_words) if opts.mode in ("keyword", "hybrid") else None
    if match:
        found_pairs = store.keyword_candidates(match, fetch, before, since, opts.column_weights)
        for rank, p in enumerate(keep(found_pairs), 1):
            keyword_ranks[p.id] = rank
            pairs_by_id[p.id] = p

    hits = []
    for pid, pair in pairs_by_id.items():
        score = 0.0
        if pid in vector_ranks:
            score += 1.0 / (RRF_K + vector_ranks[pid])
        if pid in keyword_ranks:
            score += opts.keyword_weight / (RRF_K + keyword_ranks[pid])
        if opts.recency_half_life and before is not None:
            age_days = max(0.0, before - pair.replied_at) / 86400
            score *= 0.5 ** (age_days / opts.recency_half_life)
        hits.append(Hit(pair, score, vector_ranks.get(pid), keyword_ranks.get(pid)))
    hits.sort(key=lambda h: (-h.score, h.pair.id))
    return dedupe_replies(hits)[:opts.k]


def dedupe_replies(hits: list[Hit]) -> list[Hit]:
    """Keep the best hit for each distinct reply text, so the examples show different answers."""
    seen: set[str] = set()
    out = []
    for h in hits:
        key = normalise(h.pair.reply)
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out
