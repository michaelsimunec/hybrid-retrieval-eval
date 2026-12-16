"""End-to-end demo on invented data, with stand-in judges and drafter. No network, no model, no key.

Writes examples/sample_log.jsonl (an invented message log), examples/sample_prompt.txt (one draft prompt with
retrieved examples in it) and examples/report.md (a stand-in evaluation run whose numbers mean nothing).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from retrieval.chat import draft_prompt  # noqa: E402
from retrieval.embed import StubEmbedder  # noqa: E402
from retrieval.evaluate import EvalConfig  # noqa: E402
from retrieval.messages import by_conversation, write_log  # noqa: E402
from retrieval.pairing import build_pairs  # noqa: E402
from retrieval.pipeline import build_store, evaluate_log, stand_ins  # noqa: E402
from retrieval.prompt import retrieve  # noqa: E402
from retrieval.report import render  # noqa: E402
from retrieval.synth import generate  # noqa: E402


def main() -> None:
    messages = generate(seed=11, conversations=120)
    write_log(HERE / "sample_log.jsonl", messages)
    embedder = StubEmbedder()
    cfg = EvalConfig(seed=9, held_out=30, resamples=1000)

    # One live-style prompt: a conversation whose last line is the customer's, with examples from the store.
    with tempfile.TemporaryDirectory() as tmp:
        store = build_store(messages, embedder, Path(tmp) / "store.db", cfg.fmt)
        try:
            waiting = next(c for c, msgs in by_conversation(messages).items() if msgs[-1].direction == "in")
            at = by_conversation(messages)[waiting][-1].ts + 1
            found = retrieve(store, embedder, messages, waiting, at)
        finally:
            store.close()
    (HERE / "sample_prompt.txt").write_text(draft_prompt(messages, waiting, at, found.block) + "\n", encoding="utf-8")

    relevance, drafter, judges = stand_ins(cfg.seed)
    run = evaluate_log(messages, embedder, cfg, relevance, drafter, judges)
    (HERE / "report.md").write_text(render(run, stand_in=True), encoding="utf-8")
    print(f"{len(build_pairs(messages))} pairs from {len(messages)} messages; wrote report.md, "
          f"sample_prompt.txt and sample_log.jsonl in {HERE}")


if __name__ == "__main__":
    main()
