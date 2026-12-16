"""The Markdown report: the method and the measured numbers, with no claim about what they mean."""

from __future__ import annotations

import math

from .evaluate import EvalRun, Interval

STAND_IN_BANNER = (
    "> **Stand-in run.** The judges and the drafter in this run are deterministic stand-ins, and the data is "
    "invented. The stand-in drafter picks a generic reply from a small pool at random and ignores any examples "
    "it is shown, and the stand-in judges score by word overlap with the reply actually sent plus seeded noise. "
    "Any difference between arms is therefore noise or an artefact of that scoring. Every number below only shows "
    "that the harness runs end to end. None of it says anything about any retrieval method, any model or any "
    "real conversation."
)
STAND_IN_NOTE = "*Stand-in run: invented data and stand-in judges and drafter, so these values mean nothing.*"

METHOD = """\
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
"""


def fmt(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def span(i: Interval | None) -> str:
    return "n/a" if i is None else f"{fmt(i.mean)} ({fmt(i.lo)} to {fmt(i.hi)})"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def fmt_p(p: float | None, stand_in: bool) -> str:
    return "n/a (stand-in)" if stand_in and p is not None else fmt(p)


def render(run: EvalRun, stand_in: bool = False) -> str:
    cfg = run.cfg

    def heading(title: str) -> list[str]:
        return [f"## {title}", "", *([STAND_IN_NOTE, ""] if stand_in else [])]

    out = ["# Retrieval evaluation report", ""]
    if stand_in:
        out += [STAND_IN_BANNER, ""]
    out += [*heading("Method"), METHOD, *heading("Setup"), table(["Setting", "Value"], [
        ["Seed", str(cfg.seed)], ["Pairs in the store", str(run.pairs)], ["Held-out situations", str(run.held)],
        ["Top k", str(cfg.k)], ["Bootstrap resamples", str(cfg.resamples)],
        ["Minimum kappa for a judged rule", fmt(cfg.min_kappa, 2)], ["Embedder", run.embedder],
        ["Text format", cfg.fmt], ["Arms", ", ".join(run.arms)], ["Relevance judge", run.relevance_judge],
        ["Drafter", run.drafter], ["Draft judges", ", ".join(run.judges)],
        ["Situations usable in the replay", f"{run.cases} of {run.held}"]]), ""]

    out += [*heading("A. Retrieval alone"), table(
        ["Arm", "Situations", "Relevance (0..1)", "A 2 in the top k", "At least a 1", "Found nothing"],
        [[r.arm, str(r.situations), span(r.relevance), span(r.has_two), span(r.has_one), str(r.empty)]
         for r in run.retrieval]), ""]

    for judge, rows in run.replay.items():
        out += [*heading(f"B. Replay, scored by {judge}"), table(
            ["Arm", "Content (1..5)", "Tone (1..5)", "Wins / losses / ties", "Paired difference", "Sign test p",
             "Latency p50 / p95 (s)", "Tokens in / out", "Cost (USD)"],
            [[r.arm, span(r.content), span(r.tone),
              "baseline" if r.wins is None else f"{r.wins} / {r.losses} / {r.ties}",
              "baseline" if r.gain is None else span(r.gain), fmt_p(r.p_value, stand_in),
              f"{fmt(r.latency_p50, 2)} / {fmt(r.latency_p95, 2)}", f"{r.tokens_in} / {r.tokens_out}",
              fmt(r.cost_usd, 4)] for r in rows]), ""]
    out += ["Token counts from the stand-in and Claude drafters are estimates (four characters a token).", ""]

    out += [*heading("C. Agreement between the two judges"), table(
        ["Yes/no call", "Drafts", "Cohen's kappa"], [[a.call, str(a.n), fmt(a.kappa)] for a in run.agreement]), ""]

    ck = run.checklist
    out += [*heading("D. Checklist"), table(
        ["Rule", "Kind", "Kappa", "Counted"] + [f"Broken in {a}" for a in run.arms],
        [[r.rule, r.kind, fmt(r.kappa), "yes" if r.counted else "no"] + [str(r.broken[a]) for a in run.arms]
         for r in ck.rules]), "",
        f"Judged rules count at kappa of {fmt(ck.min_kappa, 2)} or more. Judged cells count drafts both judges flagged.",
        "", table(["Arm", "Drafts", "Breaking a counted rule", "Share", "Only baseline broke", "Only this arm broke",
                   "McNemar p"],
                  [[a.arm, str(a.drafts), str(a.breaking), fmt(a.share),
                    "baseline" if a.only_arm is None else str(a.only_baseline),
                    "baseline" if a.only_arm is None else str(a.only_arm), fmt_p(a.p_value, stand_in)]
                   for a in ck.arms]), ""]
    return "\n".join(out)
