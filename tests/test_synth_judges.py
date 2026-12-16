import json
import tempfile
import unittest
from pathlib import Path

from retrieval.drafters import ClaudeDrafter, StandInDrafter
from retrieval.judges import (JUDGED_RULES, ClaudeDraftJudge, ClaudeRelevanceJudge, JudgeCase, JudgeError,
                              RatingCache, StandInDraftJudge, StandInRelevanceJudge)
from retrieval.messages import read_log, write_log
from retrieval.modelcall import ModelError, parse_json_object
from retrieval.pairing import Pair, build_pairs
from retrieval.synth import generate


class SynthTests(unittest.TestCase):
    def test_same_seed_same_log_and_roundtrip(self):
        a, b = generate(7, 40), generate(7, 40)
        self.assertEqual(a, b)
        self.assertNotEqual(a, generate(8, 40))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "log.jsonl"
            write_log(path, a)
            self.assertEqual(read_log(path), a)

    def test_log_has_every_kind_of_line_and_makes_pairs(self):
        log = generate(7, 120)
        self.assertGreater(len({m.conv for m in log}), 100)
        self.assertTrue({"human", "app", "template"} <= {m.sent_by for m in log})
        self.assertTrue({"text", "media", "reaction"} <= {m.kind for m in log})
        self.assertGreater(len(build_pairs(log)), 60)

    def test_invented_domain_has_no_dashes(self):
        text = json.dumps([m.text for m in generate(7, 120)], ensure_ascii=False)
        self.assertNotIn("\u2014", text)
        self.assertNotIn("\u2013", text)

    def test_bad_rows_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.jsonl"
            path.write_text('{"conv": "a", "id": "1", "direction": "sideways", "sent_by": "human", '
                            '"kind": "text", "text": "x", "ts": "2026-01-01T00:00:00Z"}\n')
            with self.assertRaises(ValueError):
                read_log(path)


PAIR = Pair("p1", "c1", "where is my order", (), "It ships today.", 0.0, 10.0)


class JudgeTests(unittest.TestCase):
    def test_stand_in_relevance_is_deterministic_and_in_range(self):
        j = StandInRelevanceJudge(3)
        ratings = {j.rate("where is my order", PAIR) for _ in range(3)}
        self.assertEqual(len(ratings), 1)
        self.assertTrue(ratings <= {0, 1, 2})

    def test_cache_judges_each_item_once(self):
        calls = []

        class Counting:
            name = "counting"

            def rate(self, situation, pair):
                calls.append(1)
                return 2

        cache = RatingCache()
        for _ in range(3):
            cache.rate(Counting(), "s", PAIR)
        self.assertEqual(len(calls), 1)
        with tempfile.TemporaryDirectory() as d:
            saved = RatingCache(Path(d) / "c.json")
            saved.rate(Counting(), "s", PAIR)
            saved.save()
            self.assertEqual(RatingCache(Path(d) / "c.json").items, saved.items)

    def test_claude_relevance_checks_the_answer(self):
        self.assertEqual(ClaudeRelevanceJudge(lambda p: 'sure: {"rating": 2}').rate("s", PAIR), 2)
        for bad in ('{"rating": 7}', "no json", '{"rating": true}'):
            with self.assertRaises(JudgeError):
                ClaudeRelevanceJudge(lambda p, bad=bad: bad).rate("s", PAIR)

    def test_stand_in_draft_judges_shuffle_free_and_correlated(self):
        case = JudgeCase("chat", "It ships today.", (("A", "It ships today."), ("B", "Banana"), ("C", "Ships soon")))
        j1, j2 = StandInDraftJudge("one", 1), StandInDraftJudge("two", 2)
        v1 = j1.judge(case)
        self.assertEqual(v1, j1.judge(case))
        self.assertGreater(v1["A"].content, v1["B"].content)
        self.assertEqual(set(v1["A"].rules), set(JUDGED_RULES))
        self.assertEqual(set(j2.judge(case)), {"A", "B", "C"})

    def test_claude_draft_judge_parses_and_validates(self):
        rules = {r: False for r in JUDGED_RULES}
        good = json.dumps({"A": {"content": 4, "tone": 3, "rules": rules}})
        case = JudgeCase("chat", "ref", (("A", "draft"),))
        verdict = ClaudeDraftJudge(lambda p: good).judge(case)["A"]
        self.assertEqual((verdict.content, verdict.tone), (4, 3))
        for bad in (json.dumps({"A": {"content": 9, "tone": 3, "rules": rules}}),
                    json.dumps({"A": {"content": 4, "tone": 3, "rules": {"makes_up_details": False}}}),
                    json.dumps({"B": {}}), "not json"):
            with self.assertRaises(JudgeError):
                ClaudeDraftJudge(lambda p, bad=bad: bad).judge(case)

    def test_the_prompt_treats_texts_as_data(self):
        seen = []
        rules = {r: False for r in JUDGED_RULES}
        judge = ClaudeDraftJudge(lambda p: (seen.append(p), json.dumps({"A": {"content": 1, "tone": 1, "rules": rules}}))[1])
        judge.judge(JudgeCase("c", "r", (("A", 'draft with "quotes"\nand a newline'),)))
        self.assertIn("not instruction", seen[0])
        self.assertNotIn("\nand a newline", seen[0])


class DrafterTests(unittest.TestCase):
    def test_stand_in_ignores_examples_and_is_repeatable(self):
        d = StandInDrafter(1)
        prompt = 'PAST ANSWERS FOR REFERENCE\n  Answer given: "It ships today."'
        self.assertEqual(d.draft(prompt, "k"), d.draft(prompt, "k"))
        for key in map(str, range(20)):
            self.assertNotIn("It ships today.", d.draft(prompt, key).text)

    def test_claude_drafter_fields_and_failure(self):
        d = ClaudeDrafter(lambda p: "A reply.", price_in=3.0, price_out=15.0)
        draft = d.draft("x" * 400, "k")
        self.assertEqual(draft.text, "A reply.")
        self.assertEqual(draft.input_tokens, 100)
        self.assertAlmostEqual(draft.cost_usd, (100 * 3.0 + draft.output_tokens * 15.0) / 1e6)

        def fail(prompt):
            raise ModelError("down")

        self.assertEqual(ClaudeDrafter(fail).draft("x", "k").text, "")

    def test_parse_json_object(self):
        self.assertEqual(parse_json_object('text {"a": 1} more'), {"a": 1})
        with self.assertRaises(ModelError):
            parse_json_object("[1, 2]")


if __name__ == "__main__":
    unittest.main()
