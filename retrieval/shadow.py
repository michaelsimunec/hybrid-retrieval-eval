"""Shadow mode: a hidden twin of a real draft, written with examples, kept only inside the real draft's record.

The twin is never a draft of its own, never shown and never sent. It exists so a later evaluation can compare
the real draft with one that had examples, on the same moment. It is skipped when the conversation has moved
on, when nothing can be retrieved, and once a daily cap is reached.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .chat import draft_prompt
from .drafters import Drafter
from .embed import Embedder
from .messages import Message, format_time
from .pairing import PairingConfig
from .prompt import retrieve
from .search import SearchOptions
from .situation import DEFAULT_FORMAT
from .store import Store

DAY = 86400


class DraftLog:
    """Real drafts, one row each. The row's JSON record holds the shadow twin, if there is one."""

    def __init__(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("create table if not exists drafts (id integer primary key, conv text not null, "
                          "trigger_id text not null, created_at real not null, text text not null, "
                          "record text not null default '{}')")

    def close(self) -> None:
        self.conn.close()

    def add(self, conv: str, trigger_id: str, text: str, created_at: float) -> int:
        with self.conn:
            cur = self.conn.execute("insert into drafts (conv, trigger_id, created_at, text) values (?, ?, ?, ?)",
                                    (conv, trigger_id, created_at, text))
        return int(cur.lastrowid)

    def get(self, draft_id: int) -> sqlite3.Row:
        self.conn.row_factory = sqlite3.Row
        row = self.conn.execute("select * from drafts where id = ?", (draft_id,)).fetchone()
        if row is None:
            raise KeyError(f"no draft {draft_id}")
        return row

    def record(self, draft_id: int) -> dict:
        return json.loads(self.get(draft_id)["record"])

    def set_shadow(self, draft_id: int, shadow: dict) -> None:
        record = self.record(draft_id)
        record["shadow"] = shadow
        with self.conn:
            self.conn.execute("update drafts set record = ? where id = ?", (json.dumps(record), draft_id))

    def shadows_on_day(self, day: int) -> int:
        """How many twins were written on this UTC day (days since the epoch)."""
        count = 0
        for (raw,) in self.conn.execute("select record from drafts"):
            shadow = json.loads(raw).get("shadow")
            if shadow and shadow.get("day") == day:
                count += 1
        return count


@dataclass(frozen=True)
class ShadowOutcome:
    status: str          # written, exists, cap, moved_on, no_store, no_hits
    text: str | None = None


def write_shadow(log: DraftLog, draft_id: int, messages: list[Message], store: Store | None,
                 embedder: Embedder | None, drafter: Drafter, now: float, daily_cap: int = 20,
                 opts: SearchOptions = SearchOptions(), fmt: str = DEFAULT_FORMAT,
                 pairing: PairingConfig = PairingConfig()) -> ShadowOutcome:
    """Write the twin for a real draft, or say why not. Retrieval uses the real draft's own timestamp, so
    both versions see the same pairs."""
    row = log.get(draft_id)
    if "shadow" in json.loads(row["record"]):
        return ShadowOutcome("exists")
    if log.shadows_on_day(int(now // DAY)) >= daily_cap:
        return ShadowOutcome("cap")
    conv_messages = [m for m in messages if m.conv == row["conv"]]
    latest = max(conv_messages, key=lambda m: (m.ts, m.id), default=None)
    if latest is None or latest.id != row["trigger_id"]:
        return ShadowOutcome("moved_on")
    if store is None or embedder is None:
        return ShadowOutcome("no_store")
    found = retrieve(store, embedder, messages, row["conv"], row["created_at"], opts, fmt, pairing)
    if not found.block:
        return ShadowOutcome("no_hits")
    twin = drafter.draft(draft_prompt(messages, row["conv"], row["created_at"], found.block, pairing),
                         f"shadow-{draft_id}")
    log.set_shadow(draft_id, {"text": twin.text, "pair_ids": [h.pair.id for h in found.hits],
                              "retrieved_at": format_time(now), "day": int(now // DAY)})
    return ShadowOutcome("written", twin.text)
