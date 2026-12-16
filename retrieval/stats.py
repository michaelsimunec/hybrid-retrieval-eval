"""Small statistics in pure Python: bootstrap, exact sign test, exact McNemar, Cohen's kappa, percentiles."""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0..100) by linear interpolation between order statistics."""
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (pos - lo) * (ordered[hi] - ordered[lo])


def bootstrap_ci(values: Sequence[float], resamples: int = 1500, seed: int = 0, level: float = 95.0,
                 stat: Callable[[Sequence[float]], float] = mean) -> tuple[float, float]:
    """A percentile bootstrap interval for `stat` over `values`, resampling items with replacement."""
    if not values:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    stats = [stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples)]
    tail = (100 - level) / 2
    return percentile(stats, tail), percentile(stats, 100 - tail)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test: ties are left out, and the chance of a split at least this uneven under
    a fair coin is doubled and capped at 1."""
    n = wins + losses
    if n == 0:
        return 1.0
    low = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact McNemar test on the discordant pairs, which is the sign test on them."""
    return sign_test(only_a, only_b)


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Agreement beyond chance for two yes/no raters. When both raters give the same call on every item,
    chance agreement is total and the formula divides by zero; identical calls are reported as full
    agreement (1.0), not as NaN. NaN is returned only for no items at all."""
    if len(a) != len(b):
        raise ValueError("the two raters must have the same number of calls")
    n = len(a)
    if n == 0:
        return float("nan")
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)
