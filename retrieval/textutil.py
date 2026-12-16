"""Small text helpers shared by pairing, search and the prompt block."""

from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")

# A short standard English list: articles, pronouns, auxiliaries and common function words.
STOP_WORDS = frozenset("""
a an the and or but if of at by for with about against between into through during before after above below
to from up down in on off over under again then once here there when where why how all any both each few more
most other some such no nor not only own same so than too very can will just should now is are was were be been
being have has had having do does did doing i me my we our you your he him his she her it its they them their
what which who whom this that these those am would could
""".split())


def normalise(text: str) -> str:
    """Lowercase, digits to #, punctuation dropped, spaces collapsed. Used to spot repeated texts."""
    text = re.sub(r"\d+", "#", text.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s#]", " ", text)).strip()


def one_line(text: str, limit: int | None = None) -> str:
    """Newlines and runs of spaces become single spaces, optionally cut to `limit` characters."""
    text = re.sub(r"\s+", " ", text).strip()
    if limit is not None and len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def keyword_tokens(text: str, max_words: int = 16) -> list[str]:
    """Distinct tokens of two or more letters or digits, minus the stop list, at most `max_words`."""
    seen: dict[str, None] = {}
    for tok in TOKEN_RE.findall(text.lower()):
        if tok not in STOP_WORDS:
            seen.setdefault(tok)
    return list(seen)[:max_words]
