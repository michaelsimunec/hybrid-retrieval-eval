# Retrieval evaluation report

> **Stand-in run.** The judges and the drafter in this run are deterministic stand-ins, and the data is invented. The stand-in drafter picks a generic reply from a small pool at random and ignores any examples it is shown, and the stand-in judges score by word overlap with the reply actually sent plus seeded noise. Any difference between arms is therefore noise or an artefact of that scoring. Every number below only shows that the harness runs end to end. None of it says anything about any retrieval method, any model or any real conversation.

## Method

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

- **Held-out set.** Pairs whose reply falls in the chosen window, at most one per conversation, picked by a
  seeded shuffle. Every arm answers the same situations.
- **A. Retrieval alone.** Each arm returns its top k pairs, taken only from replies sent earlier than the
  held-out reply and never from the same conversation. A judge rates each found pair 0, 1 or 2 for how useful it
  is as an example for the new situation, without being told which arm found it. Ratings are cached by
  (situation, pair). Relevance is the mean rating scaled to 0..1 over a situation's found pairs (0 when nothing
  was found); the other two columns are the share of situations with a 2 and with at least a 1 in the top k.
  Intervals are 95% percentile bootstrap intervals over situations.
- **B. Replay.** The conversation is rewound to just before the person replied, so nothing after that moment is
  visible, including state derived later. Each arm drafts through the same drafter interface. A judge scores
  content and tone from 1 to 5 against the reply actually sent, with the drafts under shuffled letters.
  Each arm is compared with the no-retrieval draft per situation: wins, losses and ties on the mean of the two
  scores, the mean paired difference with a bootstrap interval, and an exact two-sided sign test on wins against
  losses. Latency, tokens and cost are summed from the drafter's own fields.
- **C. Second judge.** The same drafts are scored again by another judge in a fresh shuffled order. Cohen's
  kappa is reported on the yes/no calls.
- **D. Checklist.** Countable rules are checked in code. Judged rules are one true or false per draft per judge.
  Fixed before looking: a judged rule counts only if kappa between the two judges is at least the configured
  value, and then only on drafts both judges flag; code rules always count. Each arm's share of drafts breaking
  a counted rule is compared with the baseline by exact McNemar.
- **Reading.** Scores compare variants of one system on one set of situations. They do not grade quality in
  general, because the reply actually sent is often not the only good reply.

## Setup

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

| Setting | Value |
|---|---|
| Seed | 9 |
| Pairs in the store | 97 |
| Held-out situations | 30 |
| Top k | 4 |
| Bootstrap resamples | 1000 |
| Minimum kappa for a judged rule | 0.50 |
| Embedder | stub-ngram-256 |
| Text format | with-context |
| Arms | no-retrieval, keyword, vector, hybrid-rrf, hybrid-weighted, recent-window |
| Relevance judge | stand-in-relevance-9 |
| Drafter | stand-in-drafter-9 |
| Draft judges | stand-in-judge-1, stand-in-judge-2 |
| Situations usable in the replay | 30 of 30 |

## A. Retrieval alone

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

| Arm | Situations | Relevance (0..1) | A 2 in the top k | At least a 1 | Found nothing |
|---|---|---|---|---|---|
| keyword | 30 | 0.279 (0.188 to 0.367) | 0.333 (0.167 to 0.500) | 0.633 (0.467 to 0.800) | 10 |
| vector | 30 | 0.279 (0.192 to 0.367) | 0.333 (0.167 to 0.500) | 0.667 (0.500 to 0.833) | 9 |
| hybrid-rrf | 30 | 0.275 (0.188 to 0.358) | 0.333 (0.167 to 0.500) | 0.667 (0.500 to 0.833) | 9 |
| hybrid-weighted | 30 | 0.275 (0.188 to 0.358) | 0.333 (0.167 to 0.500) | 0.667 (0.500 to 0.833) | 9 |
| recent-window | 30 | 0.142 (0.087 to 0.204) | 0.200 (0.067 to 0.367) | 0.567 (0.367 to 0.767) | 9 |

## B. Replay, scored by stand-in-judge-1

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

| Arm | Content (1..5) | Tone (1..5) | Wins / losses / ties | Paired difference | Sign test p | Latency p50 / p95 (s) | Tokens in / out | Cost (USD) |
|---|---|---|---|---|---|---|---|---|
| no-retrieval | 1.533 (1.267 to 1.800) | 3.633 (3.333 to 3.933) | baseline | baseline | n/a | 1.39 / 1.87 | 3985 / 642 | 0.0000 |
| keyword | 1.400 (1.167 to 1.633) | 3.533 (3.200 to 3.900) | 6 / 8 / 16 | -0.117 (-0.333 to 0.083) | n/a (stand-in) | 1.43 / 1.95 | 10575 / 615 | 0.0000 |
| vector | 1.633 (1.400 to 1.867) | 3.633 (3.333 to 3.900) | 9 / 7 / 14 | 0.050 (-0.133 to 0.217) | n/a (stand-in) | 1.44 / 1.91 | 11093 / 632 | 0.0000 |
| hybrid-rrf | 1.633 (1.333 to 1.933) | 3.733 (3.433 to 4.033) | 9 / 6 / 15 | 0.100 (-0.133 to 0.334) | n/a (stand-in) | 1.40 / 1.84 | 11159 / 673 | 0.0000 |
| hybrid-weighted | 1.700 (1.433 to 2.000) | 3.500 (3.233 to 3.767) | 7 / 8 / 15 | 0.017 (-0.217 to 0.267) | n/a (stand-in) | 1.48 / 1.91 | 11143 / 631 | 0.0000 |
| recent-window | 1.733 (1.433 to 2.033) | 3.433 (3.167 to 3.700) | 8 / 10 / 12 | 0.000 (-0.233 to 0.250) | n/a (stand-in) | 1.47 / 1.88 | 11194 / 605 | 0.0000 |

## B. Replay, scored by stand-in-judge-2

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

| Arm | Content (1..5) | Tone (1..5) | Wins / losses / ties | Paired difference | Sign test p | Latency p50 / p95 (s) | Tokens in / out | Cost (USD) |
|---|---|---|---|---|---|---|---|---|
| no-retrieval | 1.533 (1.300 to 1.767) | 3.633 (3.333 to 3.933) | baseline | baseline | n/a | 1.39 / 1.87 | 3985 / 642 | 0.0000 |
| keyword | 1.533 (1.300 to 1.800) | 3.533 (3.200 to 3.900) | 7 / 6 / 17 | -0.050 (-0.283 to 0.167) | n/a (stand-in) | 1.43 / 1.95 | 10575 / 615 | 0.0000 |
| vector | 1.667 (1.400 to 1.900) | 3.633 (3.333 to 3.900) | 8 / 6 / 16 | 0.067 (-0.100 to 0.233) | n/a (stand-in) | 1.44 / 1.91 | 11093 / 632 | 0.0000 |
| hybrid-rrf | 1.667 (1.400 to 1.967) | 3.733 (3.433 to 4.033) | 10 / 6 / 14 | 0.117 (-0.117 to 0.350) | n/a (stand-in) | 1.40 / 1.84 | 11159 / 673 | 0.0000 |
| hybrid-weighted | 1.633 (1.367 to 1.900) | 3.500 (3.233 to 3.767) | 6 / 9 / 15 | -0.017 (-0.233 to 0.200) | n/a (stand-in) | 1.48 / 1.91 | 11143 / 631 | 0.0000 |
| recent-window | 1.767 (1.467 to 2.067) | 3.433 (3.167 to 3.700) | 7 / 9 / 14 | 0.017 (-0.200 to 0.250) | n/a (stand-in) | 1.47 / 1.88 | 11194 / 605 | 0.0000 |

Token counts from the stand-in and Claude drafters are estimates (four characters a token).

## C. Agreement between the two judges

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

| Yes/no call | Drafts | Cohen's kappa |
|---|---|---|
| content 4 or more | 180 | 1.000 |
| makes_up_details | 180 | -0.074 |
| misses_the_ask | 180 | -0.015 |
| pushy_tone | 180 | 0.615 |
| off_topic | 180 | 0.550 |

## D. Checklist

*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*

| Rule | Kind | Kappa | Counted | Broken in no-retrieval | Broken in keyword | Broken in vector | Broken in hybrid-rrf | Broken in hybrid-weighted | Broken in recent-window |
|---|---|---|---|---|---|---|---|---|---|
| makes_up_details | judged | -0.074 | no | 2 | 1 | 2 | 1 | 2 | 1 |
| misses_the_ask | judged | -0.015 | no | 0 | 0 | 0 | 2 | 1 | 0 |
| pushy_tone | judged | 0.615 | yes | 2 | 1 | 2 | 1 | 1 | 1 |
| off_topic | judged | 0.550 | yes | 5 | 4 | 6 | 5 | 4 | 3 |
| too_many_sentences | code | n/a | yes | 0 | 0 | 0 | 0 | 0 | 0 |
| too_many_questions | code | n/a | yes | 0 | 0 | 0 | 0 | 0 | 0 |
| exclamation_mark | code | n/a | yes | 3 | 4 | 4 | 2 | 2 | 6 |
| has_link | code | n/a | yes | 0 | 0 | 0 | 0 | 0 | 0 |
| has_emoji | code | n/a | yes | 0 | 0 | 0 | 0 | 0 | 0 |

Judged rules count at kappa of 0.50 or more. Judged cells count drafts both judges flagged.

| Arm | Drafts | Breaking a counted rule | Share | Only baseline broke | Only this arm broke | McNemar p |
|---|---|---|---|---|---|---|
| no-retrieval | 30 | 10 | 0.333 | baseline | baseline | n/a |
| keyword | 30 | 9 | 0.300 | 7 | 6 | n/a (stand-in) |
| vector | 30 | 12 | 0.400 | 6 | 8 | n/a (stand-in) |
| hybrid-rrf | 30 | 8 | 0.267 | 7 | 5 | n/a (stand-in) |
| hybrid-weighted | 30 | 7 | 0.233 | 8 | 5 | n/a (stand-in) |
| recent-window | 30 | 10 | 0.333 | 8 | 8 | n/a (stand-in) |
