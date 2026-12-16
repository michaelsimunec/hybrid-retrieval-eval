"""The evaluation harness: retrieval alone, end-to-end replay, a second judge, the checklist.

Every arm goes through retrieve(), the same function the query path calls. A replay rewinds the conversation to
just before the person replied, and the time filter plus the same-conversation exclusion keep the future out.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Sequence

from .chat import chat_text, draft_prompt, rewind
from .checklist import ChecklistResult, CodeRules, analyse
from .drafters import Draft, Drafter
from .embed import Embedder
from .judges import (DraftJudge, DraftVerdict, JudgeCase, JudgeError, JUDGED_RULES, RatingCache,
                     RelevanceJudge)
from .messages import Message
from .pairing import Pair, PairingConfig
from .prompt import retrieve
from .search import Reranker, SearchOptions
from .situation import DEFAULT_FORMAT, situation_text
from .stats import bootstrap_ci, cohen_kappa, mean, percentile, sign_test
from .store import Store

BASELINE = "no-retrieval"


@dataclass(frozen=True)
class Arm:
    """One way of finding examples. `opts=None` means no retrieval. An arm may bring its own `store` and
    `embedder` (another embedding model), or a `rerank` function applied to the candidates."""

    name: str
    opts: SearchOptions | None
    rerank: Reranker | None = None
    store: Store | None = None
    embedder: Embedder | None = None


def default_arms(k: int = 4, weighted: float = 0.5, window_days: float = 30) -> list[Arm]:
    return [
        Arm("keyword", SearchOptions(mode="keyword", k=k)),
        Arm("vector", SearchOptions(mode="vector", k=k)),
        Arm("hybrid-rrf", SearchOptions(mode="hybrid", k=k, keyword_weight=1.0)),
        Arm("hybrid-weighted", SearchOptions(mode="hybrid", k=k, keyword_weight=weighted)),
        Arm("recent-window", SearchOptions(mode="hybrid", k=k, keyword_weight=weighted, window_days=window_days)),
    ]


@dataclass(frozen=True)
class EvalConfig:
    seed: int = 11
    held_out: int = 30
    k: int = 4
    resamples: int = 1500
    min_kappa: float = 0.5                 # a judged rule counts only at or above this agreement
    baseline: str = BASELINE
    fmt: str = DEFAULT_FORMAT
    since: float | None = None             # held-out replies must fall in [since, until)
    until: float | None = None


@dataclass
class Backend:
    messages: list[Message]
    store: Store
    embedder: Embedder
    fmt: str = DEFAULT_FORMAT
    pairing: PairingConfig = field(default_factory=PairingConfig)


def holdout_set(pairs: Sequence[Pair], n: int, seed: int, since: float | None = None,
            until: float | None = None) -> list[Pair]:
    """At most one pair per conversation, picked by a seeded shuffle, at most `n` of them."""
    pool = sorted((p for p in pairs if (since is None or p.replied_at >= since)
                   and (until is None or p.replied_at < until)), key=lambda p: p.id)
    random.Random(seed).shuffle(pool)
    seen: set[str] = set()
    out = []
    for p in pool:
        if p.conv not in seen:
            seen.add(p.conv)
            out.append(p)
    return out[:n]


def find_examples(backend: Backend, arm: Arm, conv: str, at: float):
    """The retrieval for one arm at one moment, through retrieve(), the function the query path also calls.
    Failures are raised, never turned into an empty result."""
    assert arm.opts is not None
    return retrieve(arm.store or backend.store, arm.embedder or backend.embedder, backend.messages, conv, at,
                    arm.opts, backend.fmt, backend.pairing, arm.rerank, strict=True)


# a) retrieval only

@dataclass(frozen=True)
class Interval:
    mean: float
    lo: float
    hi: float


@dataclass(frozen=True)
class RetrievalRow:
    arm: str
    situations: int
    relevance: Interval        # mean rating scaled to 0..1, over each situation's found pairs (0 if none)
    has_two: Interval          # share of situations with a 2 in the top k
    has_one: Interval          # share of situations with at least a 1
    empty: int                 # situations where the arm found nothing


def interval(values: Sequence[float], cfg: EvalConfig) -> Interval:
    lo, hi = bootstrap_ci(values, cfg.resamples, cfg.seed)
    return Interval(mean(values), lo, hi)


def retrieval_compare(backend: Backend, arms: Sequence[Arm], held: Sequence[Pair], judge: RelevanceJudge,
                      cache: RatingCache, cfg: EvalConfig) -> list[RetrievalRow]:
    """Each arm returns its top k from earlier pairs of other conversations. The judge sees the new situation
    and one found pair, never the arm, and ratings are cached by (situation, pair)."""
    rows = []
    for arm in (a for a in arms if a.opts is not None):
        rel, two, one, empty = [], [], [], 0
        for p in held:
            query = situation_text(p.situation, backend.fmt)
            hits = find_examples(backend, arm, p.conv, p.replied_at).hits[:cfg.k]
            ratings = [cache.rate(judge, query, h.pair) for h in hits]
            empty += not ratings
            rel.append(mean(ratings) / 2 if ratings else 0.0)
            two.append(float(2 in ratings))
            one.append(float(any(r >= 1 for r in ratings)))
        rows.append(RetrievalRow(arm.name, len(held), interval(rel, cfg), interval(two, cfg),
                                 interval(one, cfg), empty))
    cache.save()
    return rows


# b) end-to-end replay

@dataclass
class Case:
    pair: Pair
    chat: str
    drafts: dict[str, Draft]
    verdicts: dict[str, dict[str, DraftVerdict]] = field(default_factory=dict)   # judge -> arm -> verdict


def generate_cases(backend: Backend, arms: Sequence[Arm], held: Sequence[Pair], drafter: Drafter) -> list[Case]:
    """Rewind each held-out conversation to just before the reply, then draft with every arm. A situation
    where any arm gives an empty draft is left out so the arms stay paired."""
    cases = []
    for p in held:
        at = p.replied_at
        chat = chat_text(rewind(backend.messages, p.conv, at, backend.pairing), backend.pairing)
        drafts = {}
        for arm in arms:
            block = "" if arm.opts is None else find_examples(backend, arm, p.conv, at).block
            prompt = draft_prompt(backend.messages, p.conv, at, block, backend.pairing)
            drafts[arm.name] = drafter.draft(prompt, p.id)
        if all(d.text.strip() for d in drafts.values()):
            cases.append(Case(p, chat, drafts))
    return cases


def score_cases(cases: Sequence[Case], judge: DraftJudge, seed: int) -> int:
    """Score every case with a judge, drafts under letters in a shuffled order that depends on the judge, so
    a second judge sees a fresh order. Returns how many cases the judge failed on."""
    failed = 0
    for case in cases:
        arms = list(case.drafts)
        random.Random(f"{seed}|{judge.name}|{case.pair.id}").shuffle(arms)
        letters = {arm: chr(ord("A") + i) for i, arm in enumerate(arms)}
        shown = tuple((letters[arm], case.drafts[arm].text) for arm in arms)
        try:
            verdicts = judge.judge(JudgeCase(case.chat, case.pair.reply, shown))
        except JudgeError:
            failed += 1
            continue
        case.verdicts[judge.name] = {arm: verdicts[letters[arm]] for arm in arms}
    return failed


def usable(cases: Sequence[Case], *judges: str) -> list[Case]:
    return [c for c in cases if all(j in c.verdicts for j in judges)]


@dataclass(frozen=True)
class ReplayRow:
    arm: str
    n: int
    content: Interval
    tone: Interval
    wins: int | None           # against the baseline on the mean of content and tone, per situation
    losses: int | None
    ties: int | None
    gain: Interval | None      # mean paired difference with its bootstrap interval
    p_value: float | None      # exact two-sided sign test on wins against losses
    latency_p50: float
    latency_p95: float
    tokens_in: int
    tokens_out: int
    cost_usd: float


def replay_stats(cases: Sequence[Case], judge: str, arms: Sequence[str], cfg: EvalConfig) -> list[ReplayRow]:
    cases = usable(cases, judge)
    combined = {a: [(c.verdicts[judge][a].content + c.verdicts[judge][a].tone) / 2 for c in cases] for a in arms}
    rows = []
    for a in arms:
        drafts = [c.drafts[a] for c in cases]
        wins = losses = ties = gain = p = None
        if a != cfg.baseline:
            diffs = [x - y for x, y in zip(combined[a], combined[cfg.baseline])]
            wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            ties = len(diffs) - wins - losses
            gain, p = interval(diffs, cfg), sign_test(wins, losses)
        rows.append(ReplayRow(
            a, len(cases),
            interval([c.verdicts[judge][a].content for c in cases], cfg),
            interval([c.verdicts[judge][a].tone for c in cases], cfg),
            wins, losses, ties, gain, p,
            percentile([d.latency_s for d in drafts], 50), percentile([d.latency_s for d in drafts], 95),
            sum(d.input_tokens for d in drafts), sum(d.output_tokens for d in drafts),
            sum(d.cost_usd for d in drafts)))
    return rows


# c) agreement between two judges

@dataclass(frozen=True)
class AgreementRow:
    call: str
    n: int
    kappa: float


def agreement(cases: Sequence[Case], first: str, second: str) -> list[AgreementRow]:
    """Cohen's kappa on the yes/no calls: each judged rule, and "content of 4 or more"."""
    cases = usable(cases, first, second)
    pairs = [(c.verdicts[first][a], c.verdicts[second][a]) for c in cases for a in c.drafts]
    calls = {"content 4 or more": lambda v: v.content >= 4,
             **{rule: (lambda v, r=rule: v.rules[r]) for rule in JUDGED_RULES}}
    return [AgreementRow(name, len(pairs), cohen_kappa([f(x) for x, _ in pairs], [f(y) for _, y in pairs]))
            for name, f in calls.items()]


# d) checklist

def checklist(cases: Sequence[Case], first: str, second: str, arms: Sequence[str], cfg: EvalConfig,
              code: CodeRules = CodeRules()) -> ChecklistResult:
    cases = usable(cases, first, second)
    return analyse({a: [c.drafts[a].text for c in cases] for a in arms},
                   {a: [c.verdicts[first][a] for c in cases] for a in arms},
                   {a: [c.verdicts[second][a] for c in cases] for a in arms},
                   cfg.baseline, cfg.min_kappa, code)


@dataclass
class EvalRun:
    cfg: EvalConfig
    embedder: str
    pairs: int
    held: int
    arms: list[str]
    retrieval: list[RetrievalRow]
    cases: int
    skipped: int
    replay: dict[str, list[ReplayRow]]
    agreement: list[AgreementRow]
    checklist: ChecklistResult
    judges: list[str]
    drafter: str
    relevance_judge: str


def run_evaluation(backend: Backend, pairs: Sequence[Pair], arms: Sequence[Arm], relevance: RelevanceJudge,
                   drafter: Drafter, judges: tuple[DraftJudge, DraftJudge], cfg: EvalConfig = EvalConfig(),
                   cache: RatingCache | None = None) -> EvalRun:
    """All four parts on one held-out set. `arms` should hold the baseline (opts=None) for the replay."""
    held = holdout_set(pairs, cfg.held_out, cfg.seed, cfg.since, cfg.until)
    retrieval_rows = retrieval_compare(backend, arms, held, relevance, cache or RatingCache(), cfg)
    all_arms = [a for a in arms if a.name == cfg.baseline] or [Arm(cfg.baseline, None)]
    all_arms += [a for a in arms if a.opts is not None]
    cases = generate_cases(backend, all_arms, held, drafter)
    for j in judges:
        score_cases(cases, j, cfg.seed)
    names = [a.name for a in all_arms]
    first, second = judges[0].name, judges[1].name
    return EvalRun(cfg, backend.embedder.name, len(pairs), len(held), names, retrieval_rows,
                   len(usable(cases, first, second)), len(held) - len(usable(cases, first, second)),
                   {j.name: replay_stats(cases, j.name, names, cfg) for j in judges},
                   agreement(cases, first, second), checklist(cases, first, second, names, cfg),
                   [j.name for j in judges], drafter.name, relevance.name)
