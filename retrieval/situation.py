"""The text that gets embedded, built by one function for a stored pair and for a query."""

from __future__ import annotations

from .pairing import Situation
from .textutil import one_line

FORMATS = ("with-context", "customer-first", "customer-only")
DEFAULT_FORMAT = "with-context"
DEFAULT_CAP = 600


def situation_text(situation: Situation, fmt: str = DEFAULT_FORMAT, cap: int = DEFAULT_CAP) -> str:
    """The embedded text, on one line and at most `cap` characters.

    with-context: the last two context lines, then the customer's lines.
    customer-first:   the customer's lines, then the last context line.
    customer-only:    the customer's lines alone.
    """
    lead = f"Customer: {situation.lead}"
    if fmt == "with-context":
        parts = [*situation.context[-2:], lead]
    elif fmt == "customer-first":
        parts = [lead, *situation.context[-1:]]
    elif fmt == "customer-only":
        parts = [situation.lead]
    else:
        raise ValueError(f"unknown format {fmt!r}; choose one of {', '.join(FORMATS)}")
    return one_line(" | ".join(parts), cap)
