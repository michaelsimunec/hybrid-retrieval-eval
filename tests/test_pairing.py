import unittest

from retrieval.pairing import PairingConfig, build_pairs, situation_now
from tests.helpers import Log, T0


class PairingTests(unittest.TestCase):
    def test_lead_run_context_and_burst(self):
        log = (Log().them("a", "hello", 0).us("a", "Hi, how can we help?", 60)
               .them("a", "my parcel is late", 600).them("a", "order 123", 620)
               .us("a", "Sorry, checking now.", 900).us("a", "It ships today.", 960))
        pairs = build_pairs(log.messages)
        self.assertEqual(len(pairs), 2)
        second = pairs[1]
        self.assertEqual(second.lead, "my parcel is late / order 123")
        self.assertEqual(second.reply, "Sorry, checking now.\nIt ships today.")
        self.assertEqual(second.context, ("Customer: hello", "Shop: Hi, how can we help?"))
        self.assertEqual(second.id, "m5")                      # id of the first reply message
        self.assertEqual(second.replied_at, T0 + 900)

    def test_burst_gap_splits_replies(self):
        cfg = PairingConfig(burst_gap_s=100)
        log = Log().them("a", "question", 0).us("a", "first", 30).us("a", "much later", 500)
        pairs = build_pairs(log.messages, cfg)
        self.assertEqual([p.reply for p in pairs], ["first"])   # the late line answers nothing

    def test_whole_burst_dropped_if_any_part_not_typed_by_a_person(self):
        log = (Log().them("a", "question", 0).us("a", "typed", 30).us("a", "auto", 40, sent_by="app"))
        self.assertEqual(build_pairs(log.messages), [])

    def test_media_reply_is_not_typed(self):
        log = Log().them("a", "question", 0).us("a", "photo", 30, kind="media")
        self.assertEqual(build_pairs(log.messages), [])

    def test_template_text_sent_often_is_dropped(self):
        cfg = PairingConfig(template_min_count=3)
        log = Log()
        for i in range(3):
            log.them(f"c{i}", "hi", 0).us(f"c{i}", f"We open at 9, ticket {i}.", 30)
        log.them("d", "hi", 0).us("d", "A one-off answer.", 30)
        pairs = build_pairs(log.messages, cfg)
        self.assertEqual([p.reply for p in pairs], ["A one-off answer."])

    def test_machine_lines_leave_the_customer_run_open(self):
        log = (Log().them("a", "where is it", 0).us("a", "Got your message", 5, sent_by="app")
               .us("a", "It ships today.", 3600))
        pairs = build_pairs(log.messages)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].lead, "where is it")

    def test_reactions_skipped_and_duplicates_read_once(self):
        log = (Log().them("a", "where is it", 0).them("a", "where is it", 1, id="dup")
               .them("a", "liked a message", 2, kind="reaction").us("a", "On its way.", 60))
        pairs = build_pairs(log.messages)
        self.assertEqual(pairs[0].lead, "where is it")

    def test_max_delay(self):
        cfg = PairingConfig(max_delay_s=1000)
        log = Log().them("a", "question", 0).us("a", "answer", 5000)
        self.assertEqual(build_pairs(log.messages, cfg), [])

    def test_media_is_rendered_with_its_description(self):
        log = Log().them("a", "photo of a cracked mug", 0, kind="media").us("a", "Sorry!", 30)
        self.assertEqual(build_pairs(log.messages)[0].lead, "[media] photo of a cracked mug")

    def test_ids_are_stable(self):
        log = Log().them("a", "question", 0).us("a", "answer", 30)
        self.assertEqual(build_pairs(log.messages), build_pairs(list(reversed(log.messages))))

    def test_current_situation(self):
        log = Log().them("a", "hello", 0).us("a", "Hi", 10).them("a", "late order", 100)
        s = situation_now(log.messages, "a")
        self.assertEqual((s.lead, s.context), ("late order", ("Customer: hello", "Shop: Hi")))
        self.assertIsNone(situation_now(Log().them("a", "x", 0).us("a", "y", 5).messages, "a"))
        self.assertIsNone(situation_now(log.messages, "missing"))

    def test_current_situation_ignores_the_future(self):
        log = Log().them("a", "one", 0).us("a", "reply", 10).them("a", "two", 100)
        s = situation_now(log.messages, "a", upto=T0 + 100)     # the line at 100 is not yet visible
        self.assertIsNone(s)


if __name__ == "__main__":
    unittest.main()
