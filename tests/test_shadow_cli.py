import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from retrieval.__main__ import main
from retrieval.drafters import StandInDrafter
from retrieval.embed import StubEmbedder
from retrieval.pairing import build_pairs
from retrieval.shadow import DAY, DraftLog, write_shadow
from retrieval.store import Store
from tests.helpers import T0, Log


def setup(tmp: str, test: unittest.TestCase):
    log = Log()
    log.them("old", "where is my order, it has not arrived", 0).us("old", "It ships today.", 600)
    log.them("now", "my order has not arrived", 5000, id="trigger")
    emb = StubEmbedder(64)
    store = Store.open(Path(tmp) / "s.db", emb)
    store.add_pairs(build_pairs(log.messages))
    drafts = DraftLog(Path(tmp) / "d.db")
    test.addCleanup(store.close)
    test.addCleanup(drafts.close)
    draft_id = drafts.add("now", "trigger", "Real draft text.", T0 + 5100)
    return log, emb, store, drafts, draft_id


class ShadowTests(unittest.TestCase):
    def test_twin_lives_only_in_the_real_drafts_record(self):
        with tempfile.TemporaryDirectory() as d:
            log, emb, store, drafts, draft_id = setup(d, self)
            out = write_shadow(drafts, draft_id, log.messages, store, emb, StandInDrafter(1), T0 + 5200)
            self.assertEqual(out.status, "written")
            row = drafts.get(draft_id)
            self.assertEqual(row["text"], "Real draft text.")
            shadow = json.loads(row["record"])["shadow"]
            self.assertEqual(shadow["text"], out.text)
            self.assertEqual(len(shadow["pair_ids"]), 1)
            self.assertEqual(drafts.conn.execute("select count(*) from drafts").fetchone()[0], 1)
            self.assertEqual(write_shadow(drafts, draft_id, log.messages, store, emb, StandInDrafter(1),
                                          T0 + 5300).status, "exists")

    def test_skipped_when_the_conversation_moved_on(self):
        with tempfile.TemporaryDirectory() as d:
            log, emb, store, drafts, draft_id = setup(d, self)
            log.us("now", "A person already answered.", 5150)
            out = write_shadow(drafts, draft_id, log.messages, store, emb, StandInDrafter(1), T0 + 5200)
            self.assertEqual(out.status, "moved_on")
            self.assertNotIn("shadow", drafts.record(draft_id))

    def test_daily_cap_and_missing_store_and_no_hits(self):
        with tempfile.TemporaryDirectory() as d:
            log, emb, store, drafts, draft_id = setup(d, self)
            now = T0 + 5200
            self.assertEqual(write_shadow(drafts, draft_id, log.messages, store, emb, StandInDrafter(1), now,
                                          daily_cap=0).status, "cap")
            self.assertEqual(write_shadow(drafts, draft_id, log.messages, None, emb, StandInDrafter(1), now).status,
                             "no_store")
            empty = Store.open(Path(d) / "empty.db", emb)
            self.addCleanup(empty.close)
            self.assertEqual(write_shadow(drafts, draft_id, log.messages, empty, emb, StandInDrafter(1), now).status,
                             "no_hits")
            self.assertEqual(write_shadow(drafts, draft_id, log.messages, store, emb, StandInDrafter(1), now,
                                          daily_cap=1).status, "written")
            second = drafts.add("now", "trigger", "Another.", T0 + 5100)
            self.assertEqual(write_shadow(drafts, second, log.messages, store, emb, StandInDrafter(1), now + 5,
                                          daily_cap=1).status, "cap")
            later = write_shadow(drafts, second, log.messages, store, emb, StandInDrafter(1), now + DAY, daily_cap=1)
            self.assertEqual(later.status, "written")


class CliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(main(list(args)), 0)
        return buf.getvalue()

    def test_synth_index_search_eval_draft(self):
        with tempfile.TemporaryDirectory() as d:
            log, store, out = f"{d}/log.jsonl", f"{d}/s.db", f"{d}/report.md"
            self.assertIn("wrote", self.run_cli("synth", "--seed", "7", "--conversations", "50", "--out", log))
            self.assertIn("added", self.run_cli("index", "--log", log, "--store", store))
            self.assertIn("added 0", self.run_cli("index", "--log", log, "--store", store))
            found = self.run_cli("search", "where is my order", "--store", store, "--k", "2")
            self.assertIn("reply:", found)
            self.run_cli("eval", "--log", log, "--out", out, "--held-out", "8", "--resamples", "100")
            self.assertIn("Stand-in run", Path(out).read_text())
            conv = "c0001"
            from retrieval.messages import read_log
            msgs = [m for m in read_log(log) if m.conv == conv]
            if msgs[-1].direction == "in":
                self.assertIn("draft 1", self.run_cli("draft", "--log", log, "--conv", conv,
                                                      "--drafts", f"{d}/d.db"))


if __name__ == "__main__":
    unittest.main()
