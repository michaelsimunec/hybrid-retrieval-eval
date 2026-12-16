"""Command line: python3 -m retrieval {synth,index,search,eval,draft}."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import synth as synth_mod
from .drafters import StandInDrafter
from .embed import make_embedder
from .evaluate import EvalConfig
from .messages import by_conversation, parse_time, read_log, write_log
from .pairing import build_pairs
from .pipeline import claude_set, evaluate_log, stand_ins
from .report import render
from .search import MODES, SearchOptions, search
from .shadow import DraftLog, write_shadow
from .situation import DEFAULT_FORMAT, FORMATS, Situation, situation_text
from .store import Store
from .chat import draft_prompt


def cmd_synth(a: argparse.Namespace) -> int:
    messages = synth_mod.generate(a.seed, a.conversations)
    write_log(a.out, messages)
    print(f"wrote {len(messages)} messages in {a.conversations} conversations to {a.out}")
    return 0


def cmd_index(a: argparse.Namespace) -> int:
    store = Store.open(a.store, make_embedder(a.embedder), a.format)
    added = store.index(build_pairs(read_log(a.log)), a.lookback_days * 86400)
    print(f"added {added} pairs; the store holds {store.count()}")
    store.close()
    return 0


def cmd_search(a: argparse.Namespace) -> int:
    embedder = make_embedder(a.embedder)
    store = Store.open(a.store, embedder, a.format, readonly=True)
    vec = embedder.embed([situation_text(Situation(a.query, (), 0.0), a.format)])[0] if a.mode != "keyword" else None
    before = parse_time(a.before) if a.before else None
    opts = SearchOptions(mode=a.mode, k=a.k, keyword_weight=a.keyword_weight, recency_half_life=a.recency_half_life)
    for n, h in enumerate(search(store, vec, a.query, opts, before=before), 1):
        print(f"{n}. score {h.score:.5f} vector rank {h.vector_rank} keyword rank {h.keyword_rank}\n"
              f"   customer: {h.pair.lead}\n   reply:    {h.pair.reply}")
    store.close()
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    messages = read_log(a.log)
    cfg = EvalConfig(seed=a.seed, held_out=a.held_out, k=a.k, resamples=a.resamples, min_kappa=a.min_kappa,
                     fmt=a.format)
    use_claude = a.judge == "claude"
    relevance, drafter, judges = claude_set() if use_claude else stand_ins(a.seed)
    run = evaluate_log(messages, make_embedder(a.embedder), cfg, relevance, drafter, judges, a.store)
    Path(a.out).write_text(render(run, stand_in=not use_claude), encoding="utf-8")
    print(f"wrote {a.out}")
    return 0


def cmd_draft(a: argparse.Namespace) -> int:
    """Write a real draft without examples, and optionally its hidden twin with them."""
    messages = read_log(a.log)
    convo = by_conversation(messages).get(a.conv)
    if not convo or convo[-1].direction != "in":
        print("the conversation is missing or the shop spoke last; nothing to draft", file=sys.stderr)
        return 1
    now = parse_time(a.now) if a.now else max(time.time(), convo[-1].ts + 1)
    drafter = StandInDrafter(a.seed)
    log = DraftLog(a.drafts)
    real = drafter.draft(draft_prompt(messages, a.conv, now), f"real-{a.conv}")
    draft_id = log.add(a.conv, convo[-1].id, real.text, now)
    print(f"draft {draft_id}: {real.text}")
    if a.shadow:
        embedder = make_embedder(a.embedder)
        store = Store.open(a.store, embedder, a.format, readonly=True)
        outcome = write_shadow(log, draft_id, messages, store, embedder, drafter, now, a.daily_cap)
        print(f"shadow twin: {outcome.status} (stored in the draft's record, not shown)")
        store.close()
    log.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python3 -m retrieval", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser, store: bool = True) -> None:
        sp.add_argument("--embedder", default="stub", help="stub, stub:<dim> or st:<model> (optional package)")
        sp.add_argument("--format", default=DEFAULT_FORMAT, choices=FORMATS)
        if store:
            sp.add_argument("--store", default="data/store.db")

    s = sub.add_parser("synth", help="write an invented message log")
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--conversations", type=int, default=120)
    s.add_argument("--out", default="data/log.jsonl")
    s.set_defaults(func=cmd_synth)

    s = sub.add_parser("index", help="build or extend the store from a log")
    s.add_argument("--log", required=True)
    s.add_argument("--lookback-days", type=float, default=10)
    common(s)
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("search", help="show the pairs found for a query")
    s.add_argument("query")
    s.add_argument("--mode", choices=MODES, default="hybrid")
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--keyword-weight", type=float, default=1.0)
    s.add_argument("--recency-half-life", type=float)
    s.add_argument("--before", help="ISO time; only pairs replied before it are visible")
    common(s)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("eval", help="run the evaluation and write a Markdown report")
    s.add_argument("--log", required=True)
    s.add_argument("--out", default="data/report.md")
    s.add_argument("--judge", choices=["stand-in", "claude"], default="stand-in")
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--held-out", type=int, default=30)
    s.add_argument("--k", type=int, default=4)
    s.add_argument("--resamples", type=int, default=1500)
    s.add_argument("--min-kappa", type=float, default=0.5)
    common(s, store=False)
    s.add_argument("--store", help="keep the store here instead of a temporary folder")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("draft", help="write a draft for a conversation, with an optional shadow twin")
    s.add_argument("--log", required=True)
    s.add_argument("--conv", required=True)
    s.add_argument("--drafts", default="data/drafts.db")
    s.add_argument("--shadow", action="store_true")
    s.add_argument("--daily-cap", type=int, default=20)
    s.add_argument("--now", help="ISO time of the draft; defaults to the current time")
    s.add_argument("--seed", type=int, default=11)
    common(s)
    s.set_defaults(func=cmd_draft)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
