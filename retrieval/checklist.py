"""The checklist: countable rules checked in code, judged rules as one yes/no per draft per judge.

Reading fixed in advance: a judged rule counts only when the kappa between two judges is at least
`min_kappa`, and then only on drafts where both judges flag it. Code rules always count. The headline is the
share of drafts breaking at least one counted rule, per arm, compared with an exact McNemar test.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .judges import JUDGED_RULES, DraftVerdict
from .stats import cohen_kappa, mcnemar_exact

LINK = re.compile(r"https?://|www\.", re.I)
# Pictograph blocks only, so symbols such as the degree sign or a trademark sign are not emoji.
EMOJI_RANGES = ((0x1F000, 0x1FAFF), (0x2600, 0x27BF), (0x2B50, 0x2B55))
SENTENCE_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")


@dataclass(frozen=True)
class CodeRules:
    max_sentences: int = 4
    max_questions: int = 2


def sentence_count(text: str) -> int:
    return len([part for part in SENTENCE_SPLIT.split(text.strip()) if part.strip()])


def has_emoji(text: str) -> bool:
    return any(lo <= ord(c) <= hi for c in text for lo, hi in EMOJI_RANGES)


def code_rule_checks(rules: CodeRules = CodeRules()) -> dict[str, Callable[[str], bool]]:
    """Rule name -> function that is True when a draft breaks the rule."""
    return {
        "too_many_sentences": lambda t: sentence_count(t) > rules.max_sentences,
        "too_many_questions": lambda t: t.count("?") > rules.max_questions,
        "exclamation_mark": lambda t: "!" in t,
        "has_link": lambda t: bool(LINK.search(t)),
        "has_emoji": has_emoji,
    }


def code_flags(text: str, rules: CodeRules = CodeRules()) -> dict[str, bool]:
    return {name: check(text) for name, check in code_rule_checks(rules).items()}


@dataclass(frozen=True)
class RuleRow:
    rule: str
    kind: str                       # "code" or "judged"
    kappa: float | None             # judged rules only
    counted: bool
    broken: dict[str, int]          # arm -> drafts breaking it (both judges, for judged rules)


@dataclass(frozen=True)
class ArmChecklist:
    arm: str
    drafts: int
    breaking: int
    share: float
    only_baseline: int | None       # baseline broke a counted rule and this arm did not
    only_arm: int | None            # this arm broke one and the baseline did not
    p_value: float | None


@dataclass(frozen=True)
class ChecklistResult:
    min_kappa: float
    rules: list[RuleRow]
    arms: list[ArmChecklist]


def analyse(texts: dict[str, list[str]], first: dict[str, list[DraftVerdict]], second: dict[str, list[DraftVerdict]],
            baseline: str, min_kappa: float, code: CodeRules = CodeRules()) -> ChecklistResult:
    """`texts[arm][i]` is the draft of case i; `first` and `second` are the two judges' verdicts, same shape."""
    arms = list(texts)
    flat = [(arm, i) for arm in arms for i in range(len(texts[arm]))]
    rows: list[RuleRow] = []
    counted_judged: dict[str, bool] = {}
    for rule in JUDGED_RULES:
        a = [first[arm][i].rules[rule] for arm, i in flat]
        b = [second[arm][i].rules[rule] for arm, i in flat]
        kappa = cohen_kappa(a, b)
        counted = kappa >= min_kappa            # False for NaN
        counted_judged[rule] = counted
        broken = {arm: sum(first[arm][i].rules[rule] and second[arm][i].rules[rule]
                           for i in range(len(texts[arm]))) for arm in arms}
        rows.append(RuleRow(rule, "judged", kappa, counted, broken))
    code_by_arm = {arm: [code_flags(t, code) for t in texts[arm]] for arm in arms}
    for rule in code_rule_checks(code):
        rows.append(RuleRow(rule, "code", None, True,
                            {arm: sum(f[rule] for f in code_by_arm[arm]) for arm in arms}))

    def breaks(arm: str, i: int) -> bool:
        if any(code_by_arm[arm][i].values()):
            return True
        return any(counted_judged[r] and first[arm][i].rules[r] and second[arm][i].rules[r] for r in JUDGED_RULES)

    broke = {arm: [breaks(arm, i) for i in range(len(texts[arm]))] for arm in arms}
    out = []
    for arm in arms:
        n = len(broke[arm])
        total = sum(broke[arm])
        if arm == baseline:
            out.append(ArmChecklist(arm, n, total, total / n if n else float("nan"), None, None, None))
            continue
        only_base = sum(b and not a for a, b in zip(broke[arm], broke[baseline]))
        only_arm = sum(a and not b for a, b in zip(broke[arm], broke[baseline]))
        out.append(ArmChecklist(arm, n, total, total / n if n else float("nan"), only_base, only_arm,
                                mcnemar_exact(only_arm, only_base)))
    return ChecklistResult(min_kappa, rows, out)
