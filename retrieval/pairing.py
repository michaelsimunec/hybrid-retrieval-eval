"""Pairs of (situation, human reply), built from a message log.

A situation is the customer's run of messages since the shop last spoke, plus a few earlier lines as
context. The reply is the shop's burst of messages that followed. A pair is kept only when every message
in the burst was typed by a person, so an example never shows half of a machine reply. Lines sent only by the
app or a template do not count as the shop speaking: the customer's run stays open for the person's reply.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .messages import Message, by_conversation
from .textutil import normalise, one_line


@dataclass(frozen=True)
class PairingConfig:
    """Every value here is a choice, not a rule; change them to suit the data."""

    burst_gap_s: float = 20 * 60          # replies this close together are one burst
    max_delay_s: float = 5 * 86400        # a reply later than this after the customer's last line is not paired
    context_lines: int = 2                # earlier lines kept as context
    template_min_count: int = 4           # same normalised text sent this often counts as a template
    duplicate_window_s: float = 5.0       # the same text twice within this long is one message
    line_cap: int = 400                   # characters kept per message line


@dataclass(frozen=True)
class Situation:
    """What the customer said and what came before it. The same shape for a stored pair and the chat being answered."""

    lead: str
    context: tuple[str, ...]
    last_at: float                        # time of the customer's last line


@dataclass(frozen=True)
class Pair:
    id: str                               # id of the first reply message, so indexing is idempotent
    conv: str
    lead: str
    context: tuple[str, ...]
    reply: str
    lead_at: float
    replied_at: float

    @property
    def situation(self) -> Situation:
        return Situation(self.lead, self.context, self.lead_at)


def render(msg: Message, cap: int) -> str:
    text = one_line(msg.text, cap)
    return f"[media] {text}" if msg.kind == "media" else text


def clean(messages: list[Message], cfg: PairingConfig) -> list[Message]:
    """Drop reactions and read a message that was stored twice once."""
    out: list[Message] = []
    seen_ids: set[str] = set()
    for m in messages:
        if m.kind == "reaction" or m.id in seen_ids:
            continue
        twin = any(o.direction == m.direction and normalise(o.text) == normalise(m.text)
                   and m.ts - o.ts <= cfg.duplicate_window_s for o in out[-3:])
        if twin:
            continue
        seen_ids.add(m.id)
        out.append(m)
    return out


def template_texts(messages: list[Message], cfg: PairingConfig) -> set[str]:
    """Normalised outbound texts sent often enough, across the whole log, to count as templates."""
    counts = Counter(normalise(m.text) for m in messages if m.direction == "out" and m.text)
    return {t for t, n in counts.items() if n >= cfg.template_min_count}


def written_by_staff(msg: Message, templates: set[str]) -> bool:
    return (msg.direction == "out" and msg.kind == "text" and msg.sent_by == "human"
            and normalise(msg.text) not in templates)


def build_pairs(messages: list[Message], cfg: PairingConfig = PairingConfig()) -> list[Pair]:
    """All pairs in the log. Templates are counted over every conversation, even when one is read later."""
    templates = template_texts(messages, cfg)
    pairs: list[Pair] = []
    for conv, msgs in by_conversation(messages).items():
        pairs.extend(_pairs_in_conversation(conv, clean(msgs, cfg), templates, cfg))
    return pairs


def _pairs_in_conversation(conv: str, msgs: list[Message], templates: set[str],
                           cfg: PairingConfig) -> list[Pair]:
    pairs: list[Pair] = []
    lead: list[Message] = []               # the customer's run since the shop last spoke
    first_lead = 0
    i = 0
    while i < len(msgs):
        if msgs[i].direction == "in":
            if not lead:
                first_lead = i
            lead.append(msgs[i])
            i += 1
            continue
        burst = [msgs[i]]
        i += 1
        while i < len(msgs) and msgs[i].direction == "out" and msgs[i].ts - burst[-1].ts <= cfg.burst_gap_s:
            burst.append(msgs[i])
            i += 1
        if lead and all(written_by_staff(m, templates) for m in burst) \
                and burst[0].ts - lead[-1].ts <= cfg.max_delay_s:
            pairs.append(Pair(
                id=burst[0].id, conv=conv,
                lead=" / ".join(render(m, cfg.line_cap) for m in lead),
                context=_context(msgs, first_lead, cfg),
                reply="\n".join(one_line(m.text, cfg.line_cap * 2) for m in burst),
                lead_at=lead[-1].ts, replied_at=burst[0].ts))
        if any(written_by_staff(m, templates) for m in burst):
            lead = []                      # a person spoke; only machine lines leave the customer's run open
    return pairs


def _context(msgs: list[Message], before_index: int, cfg: PairingConfig) -> tuple[str, ...]:
    earlier = msgs[max(0, before_index - cfg.context_lines):before_index]
    return tuple(f"{'Customer' if m.direction == 'in' else 'Shop'}: {render(m, cfg.line_cap)}" for m in earlier)


def situation_now(messages: list[Message], conv: str, upto: float | None = None,
                      cfg: PairingConfig = PairingConfig()) -> Situation | None:
    """The situation of the chat being answered: the customer's run since the shop last spoke. None when the last
    message is ours or nothing readable is there. Messages at or after `upto` are not read."""
    msgs = clean(sorted((m for m in messages if m.conv == conv and (upto is None or m.ts < upto)),
                        key=lambda m: (m.ts, m.id)), cfg)
    if not msgs or msgs[-1].direction == "out":
        return None
    start = len(msgs)
    while start > 0 and msgs[start - 1].direction == "in":
        start -= 1
    lead = msgs[start:]
    return Situation(lead=" / ".join(render(m, cfg.line_cap) for m in lead),
                     context=_context(msgs, start, cfg), last_at=lead[-1].ts)
