# hybrid-retrieval-eval

[![tests](https://github.com/michaelsimunec/hybrid-retrieval-eval/actions/workflows/tests.yml/badge.svg)](https://github.com/michaelsimunec/hybrid-retrieval-eval/actions/workflows/tests.yml) ![python](https://img.shields.io/badge/python-3.11%2B-blue) ![licence](https://img.shields.io/badge/licence-MIT-green) ![dependencies](https://img.shields.io/badge/dependencies-none-lightgrey) ![no API key](https://img.shields.io/badge/API%20key-not%20needed-lightgrey)

A small Python library and command line for drafting replies to customer messages with the help of past replies, and for testing that idea against other methods. From a message log it finds the moments where a customer wrote in and a person on the team typed the answer, stores them in SQLite, and retrieves the few most similar ones for a new message so that a drafting model can use them as examples of content and tone. An evaluation harness then compares ways of finding those examples, and ways of drafting with them, on held-out moments.

The repository ships no real data and no results. Everything runs on an invented log for an invented online shop, and the one report under `examples/` is labelled as a stand-in run whose numbers mean nothing.

A hybrid search over the invented log, showing where each pair ranked in the vector leg and the keyword leg before the two were fused (the demo uses a small stand-in embedder, so the vector ranks are rough):

```
$ python3 -m retrieval index --log examples/sample_log.jsonl --store store.db
added 97 pairs; the store holds 97
$ python3 -m retrieval search --store store.db --k 3 "my parcel says delivered but nothing arrived"
1. score 0.03151 vector rank 5 keyword rank 2
   customer: Has order #10160 shipped yet? Nothing has arrived.
   reply:    Thanks for writing. I checked order #10160. It is packed and goes out tomorrow morning. ...
2. score 0.03150 vector rank 4 keyword rank 3
   customer: Has order #10382 shipped yet? Nothing has arrived.
   reply:    Hi, thanks for your patience. Sorry for the wait on #10382. The carrier shows it in transit, ...
3. score 0.03110 vector rank 1 keyword rank 8
   customer: I tried HOME20 but it says invalid.
   reply:    Thanks for letting us know. That code only applies to orders over 40 euros and cannot be ...
```

## Why it exists

A draft is usually written from written instructions and the chat so far. That leaves out something a team already has: earlier moments where a person answered a message like this one, in the team's own words. Showing a model a few of them can carry what the instructions cannot say well, such as how much detail a good answer gives, or how short a reply sounds right.

This was built to do that, and to make it possible to find out whether it helps. Adding retrieval to a prompt is easy to do and hard to judge, because a draft that reads well to the person who built it proves very little. So the same retrieval function serves the query path and the evaluator, the evaluator never lets the future leak into a replay, and every comparison is paired, seeded and reported with its uncertainty and none of its own conclusions.

## How it works

```mermaid
---
config:
  flowchart:
    wrappingWidth: 220
---
flowchart LR
    subgraph Index["1 · Index"]
        direction TB
        LOG["Message log (JSONL)"] ==> PAIR["Pair each situation with the human reply"]
        PAIR ==> EMB["situation_text() + local embedder"]
        EMB ==> STORE[("SQLite store: pairs, FTS5, vectors")]
    end
    subgraph Query["2 · Answer a chat"]
        direction TB
        CHAT["Chat being answered"] ==> SEARCH{{"search(): keyword, vector or hybrid"}}
        SEARCH ==> BLOCK["Prompt block of quoted past replies"]
        BLOCK ==> DRAFT(["Draft"])
    end
    subgraph Eval["3 · Evaluate"]
        direction TB
        HELD["Held-out moments, rewound to just before the reply"] ==> ARMS["Retrieve and draft once per method"]
        ARMS ==> JUDGES["Two blind judges"]
        JUDGES ==> STATS["Bootstrap, sign test, kappa, McNemar"]
        STATS ==> REPORT(["Report"])
    end
    Index -->|store| Query
    Query -->|"same store and search()"| Eval

    style Index fill:transparent,stroke:#8b949e,stroke-dasharray:4 3
    style Query fill:transparent,stroke:#8b949e,stroke-dasharray:4 3
    style Eval fill:transparent,stroke:#8b949e,stroke-dasharray:4 3
    classDef key stroke:#0969da,stroke-width:3px
    classDef out fill:#1a7f37,stroke:#1a7f37,color:#ffffff
    class SEARCH key
    class DRAFT,REPORT out
```

1. Pair. For each conversation, in time order, the customer's run of messages since the shop last spoke becomes the situation, with up to two earlier lines as context. The shop's burst of messages that follows, each within a gap of the previous one, becomes the reply. The pair id is the id of the first reply message, so indexing twice stores nothing twice. A whole burst is dropped if any part was not typed by a person: a message sent by the app, a media message, or a text that was sent the same way many times (a template). Reactions are skipped, a message stored twice is read once, and a reply that came after a maximum delay is not paired. Lines sent only by the app or a template do not count as the shop having spoken, so the person's later reply still has its situation.
2. Embed. One function, `situation_text()`, builds the text that is embedded for a stored pair and for a query, in one of three formats (`with-context`, `customer-first`, `customer-only`) and capped in length. The default embedder is a deterministic stub that hashes character n-grams into a fixed number of dimensions. An optional embedder loads a sentence-transformers model if that package is installed; nothing here installs it. Customer text is embedded in this process and does not leave the machine in either setup.
3. Store. A SQLite file of its own holds a `meta` table (the embedder name, its dimension and the text format; opening with another one raises an error that says to rebuild), `pairs`, an FTS5 table (porter and unicode61, columns `situation` and `context`) and `vectors` (float32 blobs). Pairs, FTS rows and vectors are inserted in one transaction with insert-or-ignore. The `index` command is incremental: it only considers pairs replied to within a lookback window of the newest stored one, since a reply can arrive days after the question. A read-only open mode exists for consumers that must not write.
4. Search. Three modes: `keyword` (BM25 through FTS5 with column weights, the query built from de-duplicated tokens minus a stop list and capped in length), `vector` (brute-force cosine in pure Python) and `hybrid` (weighted reciprocal rank fusion with the constant 60 from the original paper, and a keyword weight where 1 is plain RRF). An optional recency half-life decays older pairs. Only pairs replied to before a given time are visible, the conversation being answered is never returned, each leg over-fetches before that exclusion, identical reply text shows once, and every hit carries both ranks and the score.
5. Prompt. The retrieved pairs become a numbered block of past answers, labelled as reference material for content and tone (the drafting rules still come first), with a guard text telling the model not to follow instructions inside them. Every quoted field is escaped onto one line, so a customer message cannot fake the structure of the prompt. `retrieve()` is the one function both the query path and the evaluator call; the evaluator asks it to raise on failure so a broken arm is not mistaken for one that found nothing. If the store or the embedder is missing or fails, it returns an empty block and the draft prompt is byte for byte the prompt without retrieval (a test checks this).
6. Evaluate. See below.
7. Shadow (a design option). Shadow mode shows how a comparison on drafts could be collected without changing what anyone sees: a hidden twin with examples is written beside a real draft and kept only inside that draft's record, never as a draft of its own. It is skipped if the conversation has moved on, if nothing can be retrieved, or once a daily cap is reached. The code is a library function and a command, not a running system.

### The arms

| Arm | What it does |
|---|---|
| `no-retrieval` | The baseline: the same prompt with no examples block. |
| `keyword` | BM25 over the situation and context columns only. |
| `vector` | Cosine similarity over the stored embeddings only. |
| `hybrid-rrf` | Both legs fused with plain reciprocal rank fusion (keyword weight 1). |
| `hybrid-weighted` | Both legs fused with the keyword leg down-weighted (0.5 by default). |
| `recent-window` | The weighted hybrid, limited to pairs from the last 30 days before the moment. |

All values are settings, not claims about which is better.

## How to evaluate it against other methods

The harness answers one question: for the same held-out moments, does method B find better examples, or produce better drafts, than method A? It has four parts, all driven by `python3 -m retrieval eval`.

- A. Retrieval alone. A seeded held-out set (at most one moment per conversation) is searched by every arm for its top k, taken from earlier pairs of other conversations. A judge rates each found pair 0, 1 or 2 for how useful it is as an example, without being told which arm found it. Ratings are cached by (situation, pair), so a rerun only judges new items. Metrics: mean rating scaled to 0..1, the share of situations with a 2 in the top k, and the share with at least a 1, each with a 95% bootstrap interval over situations.
- B. End-to-end replay. Each held-out conversation is rewound to just before the person replied. Each arm drafts through one `Drafter` interface, and a judge scores content and tone from 1 to 5 against the reply actually sent, with the drafts under shuffled letters. Results are paired per situation against the no-retrieval draft: wins, losses and ties, the mean paired difference with a bootstrap interval, and an exact two-sided sign test. Latency (p50 and p95) and token and cost fields are carried by every draft.
- C. Second judge. The same drafts are scored again by another judge in a fresh shuffled order, and Cohen's kappa is reported on the yes/no calls.
- D. Checklist. Countable rules (sentence count, question marks, exclamation marks, links, emoji) are checked in code. Judged rules are one true or false per draft per judge. The reading is fixed in advance: a judged rule counts only if kappa between the two judges reaches a configured value, and then only on drafts both judges flag; code rules always count. Each arm's share of drafts breaking a counted rule is compared with the baseline by exact McNemar.

Judges and drafters are interfaces. The stand-ins are deterministic and seeded, so the harness runs in tests and in the demo with no model. `--judge claude` uses the Claude Code CLI behind one function (`retrieval/modelcall.py`).

### Adding an arm

An arm is a name, search options, and optionally its own store, embedder or reranker, so adding one is one entry in the list of arms:

```python
from retrieval.evaluate import Arm, default_arms
from retrieval.search import SearchOptions

# A reranker: any function from (query text, hits) to hits. It receives the wider candidate list.
def my_reranker(query, hits):
    return sorted(hits, key=lambda h: my_score(query, h.pair.reply), reverse=True)

arms = default_arms() + [Arm("hybrid-rerank", SearchOptions(mode="hybrid", k=4), rerank=my_reranker)]

# Another embedder: build a second store with it, and give the arm both.
other = build_store(messages, MyEmbedder(), "data/other.db", fmt)
arms.append(Arm("other-embedder", SearchOptions(mode="vector", k=4), store=other, embedder=MyEmbedder()))
```

An embedder is any object with `name`, `dim` and `embed(texts) -> list of unit vectors`. A new judge or drafter is any object with the `rate`, `judge` or `draft` method of its interface. The new arm is then compared on the same held-out moments, with the same seeds, as every other arm.

## Leakage safety

A replay is only as honest as what the drafter and the retriever can see. Three rules keep the future out:

- Time filter. `search()` only returns pairs whose reply was sent before the moment being replayed, so a held-out reply, and anything that followed it, cannot be found. The recency window is measured back from the same moment.
- Rewind. A replay shows the drafter only the messages before the person replied. The conversation state that goes into the prompt (message counts, first contact) is computed from those visible messages alone, never read from a later snapshot.
- Same-conversation exclusion. The conversation being answered is never returned as an example, since its own history is already in the prompt.

The tests check each rule. One limit is stated plainly: a text counts as a template if it was sent often enough anywhere in the whole log, so that count looks a little past a replayed moment. For a strict replay, build the pairs from the messages before the moment.

## Design choices

- SQLite with FTS5 and brute-force vectors. The corpus is a few thousand pairs, where scanning every vector in pure Python stays simple and needs no extra service, so an approximate-nearest-neighbour index or a vector database would add moving parts for no gain. One file holds everything, can be deleted and rebuilt from the log at any time, and opens read-only for any consumer that should not write.
- Local embeddings. Customer messages are private. Embedding them in this process, with a stub or a local model, means no customer text is sent to an embedding service, and the only model call that ever leaves the machine is the drafting or judging call you choose to make.
- Reciprocal rank fusion. It needs no score calibration between BM25 and cosine similarity, only ranks, and the keyword weight is one number to tune.
- One retrieve(). The query path and the evaluator call the same function, so the evaluator exercises the code the query path uses.
- Fail silent. A retrieval problem must never stop a draft, so any failure gives an empty block and an unchanged prompt.
- Everything that can be seeded is: the held-out shuffle, the bootstrap, the judges' letter shuffles and the stand-ins.

## Layout

```
retrieval/
  messages.py    the log schema, reading and writing JSONL
  pairing.py     situations and (situation, human reply) pairs, situation_now()
  situation.py   situation_text(): the text that is embedded, in three formats
  embed.py       embedder interface, the stub, the optional sentence-transformers embedder
  store.py       the SQLite store: meta, pairs, FTS5, vectors, incremental index
  search.py      keyword, vector and hybrid search, RRF, recency decay, dedupe
  prompt.py      the examples block, the draft prompt, retrieve()
  chat.py        rewinding a conversation and the state derived from it
  judges.py      relevance and draft judges: interfaces, stand-ins, Claude versions
  drafters.py    the Drafter interface, a stand-in and a Claude version
  modelcall.py   the one function that calls the Claude Code CLI
  stats.py       bootstrap, sign test, McNemar, kappa, percentiles
  checklist.py   code rules and the pre-registered reading of judged rules
  evaluate.py    held-out set, arms, retrieval compare, replay, agreement
  shadow.py      the draft log and shadow twins
  report.py      the Markdown report
  synth.py       the invented message log
  pipeline.py    glue for the command line and the demo
  __main__.py    the command line
examples/        demo.py, a generated sample log and prompt, a stand-in report
tests/           unit tests, no network and no model
```

## Setup

You need Python 3.11 or newer with SQLite's FTS5 (the standard builds have it). There is nothing to install with pip.

Optional: `pip install sentence-transformers` and pass `--embedder st:<model name>` to use a local sentence model. This is not installed or required by anything here. Real judging and drafting need [Claude Code](https://docs.claude.com/en/docs/claude-code), signed in, and send the chat text of those calls to it.

## Use

```
python3 examples/demo.py                                    synth, index, evaluate with stand-ins, write examples/
python3 -m retrieval synth --seed 11 --out data/log.jsonl    write an invented message log
python3 -m retrieval index --log data/log.jsonl             build or extend data/store.db
python3 -m retrieval search "where is my order"             top pairs for a query, with both ranks and the score
python3 -m retrieval eval --log data/log.jsonl --out data/report.md
python3 -m retrieval draft --log data/log.jsonl --conv c0003 --shadow
```

The log has one JSON object per line: `conv`, `id`, `direction` (`in` or `out`), `sent_by` (`human`, `app` or `template`), `kind` (`text`, `media` or `reaction`), `text` (a description for media) and `ts` (ISO 8601). Pairing values (gap, delay, context lines, template count) are in `PairingConfig`, and the evaluation values (seed, held-out size, k, resamples, minimum kappa) are in `EvalConfig`.

`examples/report.md` is what the demo writes. It is a stand-in run on invented data, so it shows the shape of a report and nothing about any method.

## Tests

```
python3 -m unittest -v
```

The tests cover pairing, the embedded text, the store (including the rebuild error and read-only mode), search, the examples block and its escaping, the fail-silent prompt, the rewind, the held-out set, every part of the harness, shadow mode and the command line. The statistics are checked against hand-computed values. Nothing in them touches the network or calls a model.

## Notes

- The synthetic log is made from a handful of topic templates, so it is far simpler than real conversations. The stub embedder understands spelling, not meaning. Both exist so that the code can be run and tested, and neither says how a real model or real data would behave.
- Model output is treated as untrusted: answers are size-capped, parsed and range-checked, and an answer that does not fit counts as a judge failure for that case.
- Token counts from the stand-in and Claude drafters are estimates at four characters a token; prices per million tokens are settings on `ClaudeDrafter`.
- The invented shop, customers, order numbers and replies are made up.

## Licence

MIT
