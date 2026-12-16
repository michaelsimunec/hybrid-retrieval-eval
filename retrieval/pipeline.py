"""Glue for the command line and the demo: build a store from a log, run an evaluation on it."""

from __future__ import annotations

import tempfile
from pathlib import Path

from .drafters import ClaudeDrafter, Drafter, StandInDrafter
from .embed import Embedder
from .evaluate import Backend, EvalConfig, EvalRun, default_arms, run_evaluation
from .judges import (ClaudeDraftJudge, ClaudeRelevanceJudge, DraftJudge, RelevanceJudge,
                     StandInDraftJudge, StandInRelevanceJudge)
from .messages import Message
from .pairing import PairingConfig, build_pairs
from .store import Store


def build_store(messages: list[Message], embedder: Embedder, path: str | Path, fmt: str,
                pairing: PairingConfig = PairingConfig()) -> Store:
    store = Store.open(path, embedder, fmt)
    store.add_pairs(build_pairs(messages, pairing))
    return store


def stand_ins(seed: int) -> tuple[RelevanceJudge, Drafter, tuple[DraftJudge, DraftJudge]]:
    return (StandInRelevanceJudge(seed), StandInDrafter(seed),
            (StandInDraftJudge("stand-in-judge-1", seed), StandInDraftJudge("stand-in-judge-2", seed + 1000)))


def claude_set() -> tuple[RelevanceJudge, Drafter, tuple[DraftJudge, DraftJudge]]:
    """Real model calls through the Claude Code CLI. Two judge names give two shuffles, not two models; point
    the second at another model by passing your own `ask` to ClaudeDraftJudge."""
    return (ClaudeRelevanceJudge(), ClaudeDrafter(),
            (ClaudeDraftJudge(name="claude-judge-1"), ClaudeDraftJudge(name="claude-judge-2")))


def evaluate_log(messages: list[Message], embedder: Embedder, cfg: EvalConfig,
                 relevance: RelevanceJudge, drafter: Drafter, judges: tuple[DraftJudge, DraftJudge],
                 store_path: str | Path | None = None, pairing: PairingConfig = PairingConfig()) -> EvalRun:
    """Build a store (in a temporary folder unless a path is given) and run all four parts on it."""
    with tempfile.TemporaryDirectory() as tmp:
        store = build_store(messages, embedder, store_path or Path(tmp) / "eval.db", cfg.fmt, pairing)
        try:
            backend = Backend(messages, store, embedder, cfg.fmt, pairing)
            return run_evaluation(backend, build_pairs(messages, pairing), default_arms(cfg.k), relevance,
                                  drafter, judges, cfg)
        finally:
            store.close()
