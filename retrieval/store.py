"""The store: its own SQLite file, disposable and rebuildable from the message log.

Tables: meta (which embedder and text format built it), pairs, pair_fts (FTS5, porter + unicode61, columns
situation and context) and vectors (float32 blobs). Vector search is brute force in pure Python, which suits a
corpus of a few thousand pairs.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Iterable

from .embed import Embedder, pack, unpack
from .pairing import Pair
from .situation import DEFAULT_FORMAT, situation_text

SCHEMA = """
create table if not exists meta (key text primary key, value text not null);
create table if not exists pairs (
    id text primary key, conv text not null, lead text not null, context text not null,
    reply text not null, lead_at real not null, replied_at real not null);
create index if not exists pairs_replied_at on pairs (replied_at);
create virtual table if not exists pair_fts using fts5(situation, context, tokenize = 'porter unicode61');
create table if not exists vectors (rowid integer primary key, vec blob not null);
"""


class RebuildError(RuntimeError):
    """The store was built with another embedder or text format. It has to be rebuilt."""


def _pair_from_row(row: sqlite3.Row) -> Pair:
    return Pair(id=row["id"], conv=row["conv"], lead=row["lead"], context=tuple(json.loads(row["context"])),
                reply=row["reply"], lead_at=row["lead_at"], replied_at=row["replied_at"])


class Store:
    def __init__(self, conn: sqlite3.Connection, embedder: Embedder, fmt: str, readonly: bool) -> None:
        self.conn = conn
        self.embedder = embedder
        self.fmt = fmt
        self.readonly = readonly

    @classmethod
    def open(cls, path: str | Path, embedder: Embedder, fmt: str = DEFAULT_FORMAT,
             readonly: bool = False) -> "Store":
        """Open or create a store. Read-only mode creates nothing and refuses a missing file."""
        path = Path(path)
        if readonly:
            if not path.exists():
                raise FileNotFoundError(f"no store at {path}")
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path)
            conn.executescript(SCHEMA)
        conn.row_factory = sqlite3.Row
        store = cls(conn, embedder, fmt, readonly)
        try:
            store._check_meta()
        except Exception:
            conn.close()
            raise
        return store

    def _check_meta(self) -> None:
        want = {"embedder": self.embedder.name, "dim": str(self.embedder.dim), "format": self.fmt}
        have = dict(self.conn.execute("select key, value from meta").fetchall()) if self._has_meta() else {}
        if not have:
            if self.readonly:
                raise RebuildError("the store is empty or unreadable; build it with the index command")
            with self.conn:
                self.conn.executemany("insert into meta values (?, ?)", want.items())
            return
        if have != want:
            raise RebuildError(f"the store was built with {have}, not {want}; delete the file and rebuild it "
                               f"with the index command")

    def _has_meta(self) -> bool:
        return self.conn.execute("select 1 from sqlite_master where name = 'meta'").fetchone() is not None

    def close(self) -> None:
        self.conn.close()

    def count(self) -> int:
        return self.conn.execute("select count(*) from pairs").fetchone()[0]

    def newest_reply(self) -> float | None:
        return self.conn.execute("select max(replied_at) from pairs").fetchone()[0]

    def known_ids(self, ids: Iterable[str]) -> set[str]:
        ids = list(ids)
        found: set[str] = set()
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            found.update(r[0] for r in self.conn.execute(f"select id from pairs where id in ({marks})", chunk))
        return found

    def add_pairs(self, pairs: list[Pair], batch: int = 32) -> int:
        """Embed and store the pairs not stored yet, in one transaction. Returns how many were new."""
        if self.readonly:
            raise RuntimeError("the store is open read-only")
        known = self.known_ids(p.id for p in pairs)
        fresh = [p for p in pairs if p.id not in known]
        vectors: list[list[float]] = []
        for i in range(0, len(fresh), batch):
            vectors.extend(self.embedder.embed([situation_text(p.situation, self.fmt)
                                                for p in fresh[i:i + batch]]))
        added = 0
        with self.conn:
            for p, vec in zip(fresh, vectors):
                cur = self.conn.execute(
                    "insert or ignore into pairs values (?, ?, ?, ?, ?, ?, ?)",
                    (p.id, p.conv, p.lead, json.dumps(p.context), p.reply, p.lead_at, p.replied_at))
                if cur.rowcount != 1:
                    continue
                self.conn.execute("insert into pair_fts (rowid, situation, context) values (?, ?, ?)",
                                  (cur.lastrowid, p.lead, " ".join(p.context)))
                self.conn.execute("insert into vectors values (?, ?)", (cur.lastrowid, pack(vec)))
                added += 1
        return added

    def index(self, pairs: list[Pair], lookback_s: float = 10 * 86400) -> int:
        """Incremental indexing: only pairs replied within `lookback_s` of the newest stored reply are
        considered, since a reply can land days after the customer's message. An empty store takes all."""
        newest = self.newest_reply()
        if newest is not None:
            pairs = [p for p in pairs if p.replied_at >= newest - lookback_s]
        return self.add_pairs(pairs)

    def keyword_candidates(self, match: str, limit: int, before: float | None,
                           since: float | None, weights: tuple[float, float]) -> list[Pair]:
        """Pairs ranked by BM25 for a prepared FTS5 MATCH string, best first."""
        sql = ("select p.* from pair_fts join pairs p on p.rowid = pair_fts.rowid where pair_fts match ?"
               + (" and p.replied_at < ?" if before is not None else "")
               + (" and p.replied_at >= ?" if since is not None else "")
               + f" order by bm25(pair_fts, {float(weights[0])}, {float(weights[1])}) limit ?")
        args: list = [match] + [x for x in (before, since) if x is not None] + [limit]
        return [_pair_from_row(r) for r in self.conn.execute(sql, args)]

    def vector_candidates(self, query: list[float], limit: int, before: float | None,
                          since: float | None) -> list[tuple[Pair, float]]:
        """Pairs ranked by cosine similarity to the query vector, best first, with the similarity."""
        sql = "select p.*, v.vec from pairs p join vectors v on v.rowid = p.rowid where 1 = 1"
        args: list = []
        if before is not None:
            sql += " and p.replied_at < ?"
            args.append(before)
        if since is not None:
            sql += " and p.replied_at >= ?"
            args.append(since)
        scored = [(sum(a * b for a, b in zip(query, unpack(r["vec"]))), r) for r in self.conn.execute(sql, args)]
        scored.sort(key=lambda t: (-t[0], t[1]["id"]))
        return [(_pair_from_row(r), s) for s, r in scored[:limit]]
