import tempfile
import unittest
from pathlib import Path

from retrieval.embed import StubEmbedder
from retrieval.pairing import Pair, build_pairs
from retrieval.search import RRF_K, SearchOptions, build_match, search
from retrieval.store import RebuildError, Store
from tests.helpers import T0, Log


def pair(pid: str, conv: str, lead: str, reply: str, replied: float, context: tuple[str, ...] = ()) -> Pair:
    return Pair(pid, conv, lead, context, reply, T0 + replied - 10, T0 + replied)


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "s.db"
        self.emb = StubEmbedder(64)

    def tearDown(self):
        self.dir.cleanup()

    def open(self, *args, **kw) -> Store:
        store = Store.open(*args, **kw)
        self.addCleanup(store.close)
        return store

    def test_meta_mismatch_asks_for_a_rebuild(self):
        self.open(self.path, self.emb).close()
        with self.assertRaisesRegex(RebuildError, "rebuild"):
            self.open(self.path, StubEmbedder(32))
        with self.assertRaisesRegex(RebuildError, "rebuild"):
            self.open(self.path, self.emb, fmt="customer-only")

    def test_insert_is_idempotent_and_keeps_all_three_tables_in_step(self):
        store = self.open(self.path, self.emb)
        pairs = [pair("a", "c1", "where is my order", "It ships today.", 100),
                 pair("b", "c2", "is the mug dishwasher safe", "Yes it is.", 200)]
        self.assertEqual(store.add_pairs(pairs), 2)
        self.assertEqual(store.add_pairs(pairs), 0)
        for table in ("pairs", "pair_fts", "vectors"):
            self.assertEqual(store.conn.execute(f"select count(*) from {table}").fetchone()[0], 2)

    def test_read_only_creates_nothing_and_cannot_write(self):
        with self.assertRaises(FileNotFoundError):
            self.open(self.path, self.emb, readonly=True)
        self.assertFalse(self.path.exists())
        self.open(self.path, self.emb).add_pairs([pair("a", "c1", "hello", "hi", 10)])
        ro = self.open(self.path, self.emb, readonly=True)
        self.assertEqual(ro.count(), 1)
        with self.assertRaises(RuntimeError):
            ro.add_pairs([pair("b", "c2", "x", "y", 20)])

    def test_incremental_index_uses_a_lookback_window(self):
        store = self.open(self.path, self.emb)
        day = 86400
        store.add_pairs([pair("old", "c1", "first question", "first answer", 0),
                         pair("new", "c2", "second question", "second answer", 20 * day)])
        more = [pair("old", "c1", "first question", "first answer", 0),
                pair("missed-old", "c3", "ancient question", "ancient answer", 5 * day),
                pair("recent", "c4", "recent question", "recent answer", 19 * day)]
        self.assertEqual(store.index(more, lookback_s=8 * day), 1)   # only the recent one is within 8 days
        self.assertEqual(store.count(), 3)

    def test_index_from_a_log_is_idempotent(self):
        log = Log().them("a", "where is it", 0).us("a", "On its way.", 60)
        store = self.open(self.path, self.emb)
        self.assertEqual(store.index(build_pairs(log.messages)), 1)
        self.assertEqual(store.index(build_pairs(log.messages)), 0)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.emb = StubEmbedder(128)
        self.store = Store.open(Path(self.dir.name) / "s.db", self.emb)
        self.addCleanup(self.store.close)
        self.pairs = [
            pair("p1", "c1", "where is my order, it has not arrived", "Order is in transit.", 100),
            pair("p2", "c2", "is the ceramic mug dishwasher safe", "Yes, dishwasher safe.", 200),
            pair("p3", "c3", "my order has not arrived yet", "It ships tomorrow.", 300),
            pair("p4", "c4", "can I change my delivery address", "Send us the new address.", 400),
        ]
        self.store.add_pairs(self.pairs)

    def tearDown(self):
        self.dir.cleanup()

    def run_search(self, text, **kw):
        opts = kw.pop("opts", SearchOptions())
        vec = self.emb.embed([text])[0]
        return search(self.store, vec, text, opts, **kw)

    def test_build_match_dedupes_drops_stop_words_and_caps(self):
        m = build_match("Where is my order, order order")
        self.assertEqual(m, '"order"')
        self.assertEqual(build_match("Parcel order PARCEL"), '"parcel" OR "order"')
        self.assertEqual(m.count("order"), 1)
        self.assertNotIn("where", m)
        self.assertIsNone(build_match("the and of to"))
        many = " ".join(f"word{i}x" for i in range(50))
        self.assertEqual(build_match(many, 24).count(" OR "), 23)

    def test_modes_find_the_matching_pair_first(self):
        for mode in ("keyword", "vector", "hybrid"):
            hits = self.run_search("where is my order", opts=SearchOptions(mode=mode, k=2), before=T0 + 1000)
            self.assertEqual(hits[0].pair.id in ("p1", "p3"), True, mode)

    def test_time_safety(self):
        hits = self.run_search("order has not arrived", before=T0 + 250, opts=SearchOptions(k=10))
        self.assertTrue(all(h.pair.replied_at < T0 + 250 for h in hits))
        self.assertNotIn("p3", [h.pair.id for h in hits])
        self.assertEqual(self.run_search("order", before=T0 + 50), [])

    def test_the_conversation_being_answered_is_excluded(self):
        hits = self.run_search("where is my order", before=T0 + 1000, skip_conversation="c1", opts=SearchOptions(k=10))
        self.assertNotIn("c1", [h.pair.conv for h in hits])

    def test_rrf_scores_and_ranks(self):
        hits = self.run_search("order has not arrived", before=T0 + 1000, opts=SearchOptions(k=10, keyword_weight=0.5))
        for h in hits:
            want = (1 / (RRF_K + h.vector_rank) if h.vector_rank else 0) + \
                   (0.5 / (RRF_K + h.keyword_rank) if h.keyword_rank else 0)
            self.assertAlmostEqual(h.score, want)
        self.assertEqual([h.score for h in hits], sorted((h.score for h in hits), reverse=True))

    def test_keyword_weight_changes_the_blend(self):
        plain = self.run_search("order arrived", before=T0 + 1000, opts=SearchOptions(k=1, mode="hybrid"))[0]
        light = self.run_search("order arrived", before=T0 + 1000,
                                opts=SearchOptions(k=1, mode="hybrid", keyword_weight=0.0))[0]
        self.assertAlmostEqual(light.score, 1 / (RRF_K + light.vector_rank))
        self.assertGreaterEqual(plain.score, light.score)

    def test_identical_replies_show_once(self):
        self.store.add_pairs([pair("p5", "c5", "order has not arrived at all", "It ships tomorrow.", 350)])
        hits = self.run_search("order has not arrived", before=T0 + 1000, opts=SearchOptions(k=10))
        replies = [h.pair.reply for h in hits]
        self.assertEqual(len(replies), len(set(replies)))

    def test_recency_half_life_prefers_newer(self):
        day = 86400
        self.store.add_pairs([pair("old", "c8", "parcel late again", "Old answer.", 0),
                              pair("fresh", "c9", "parcel late again", "Fresh answer.", 60 * day)])
        hits = self.run_search("parcel late again", before=T0 + 61 * day, opts=SearchOptions(k=2, recency_half_life=10))
        self.assertEqual(hits[0].pair.id, "fresh")

    def test_window_arm_only_sees_recent_pairs(self):
        hits = self.run_search("order", before=T0 + 1000,
                               opts=SearchOptions(k=10, window_days=500 / 86400))   # 500 seconds
        self.assertTrue(all(h.pair.replied_at >= T0 + 500 for h in hits))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            self.run_search("x", opts=SearchOptions(mode="nope"))


if __name__ == "__main__":
    unittest.main()
