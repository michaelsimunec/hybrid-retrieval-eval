import tempfile
import unittest
from pathlib import Path

from retrieval.checklist import CodeRules, analyse, code_flags, has_emoji, sentence_count
from retrieval.drafters import StandInDrafter
from retrieval.embed import StubEmbedder
from retrieval.evaluate import (BASELINE, Arm, Backend, EvalConfig, agreement, default_arms, generate_cases,
                                holdout_set, replay_stats, retrieval_compare, score_cases, usable)
from retrieval.judges import JUDGED_RULES, DraftVerdict, RatingCache, StandInDraftJudge, StandInRelevanceJudge
from retrieval.pairing import build_pairs
from retrieval.pipeline import build_store, evaluate_log, stand_ins
from retrieval.report import render
from retrieval.search import SearchOptions
from retrieval.synth import generate


class Fixture(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.messages = generate(7, 60)
        self.emb = StubEmbedder(128)
        self.store = build_store(self.messages, self.emb, Path(self.dir.name) / "s.db", "with-context")
        self.backend = Backend(self.messages, self.store, self.emb)
        self.pairs = build_pairs(self.messages)
        self.cfg = EvalConfig(held_out=12, resamples=200)

    def tearDown(self):
        self.store.close()
        self.dir.cleanup()


class HeldOutTests(Fixture):
    def test_one_per_conversation_seeded_and_bounded(self):
        a = holdout_set(self.pairs, 12, 7)
        self.assertEqual(a, holdout_set(self.pairs, 12, 7))
        self.assertNotEqual([p.id for p in a], [p.id for p in holdout_set(self.pairs, 12, 8)])
        self.assertEqual(len({p.conv for p in a}), len(a))
        self.assertLessEqual(len(a), 12)

    def test_window(self):
        mid = sorted(p.replied_at for p in self.pairs)[len(self.pairs) // 2]
        late = holdout_set(self.pairs, 100, 7, since=mid)
        self.assertTrue(all(p.replied_at >= mid for p in late))


class RetrievalCompareTests(Fixture):
    def test_rows_per_arm_and_blind_cached_judging(self):
        held = holdout_set(self.pairs, 10, 7)
        seen: list[tuple[str, str]] = []

        class Spy(StandInRelevanceJudge):
            def rate(self, situation, pair):
                seen.append((situation, pair.id))
                return super().rate(situation, pair)

        cache = RatingCache()
        rows = retrieval_compare(self.backend, default_arms(), held, Spy(1), cache, self.cfg)
        self.assertEqual([r.arm for r in rows], ["keyword", "vector", "hybrid-rrf", "hybrid-weighted", "recent-window"])
        for r in rows:
            self.assertTrue(0 <= r.relevance.mean <= 1)
            self.assertTrue(r.relevance.lo <= r.relevance.mean <= r.relevance.hi)
            self.assertLessEqual(r.has_two.mean, r.has_one.mean)
        self.assertEqual(len(seen), len(set(seen)))            # an item found by several arms is judged once
        count = len(seen)
        retrieval_compare(self.backend, default_arms(), held, Spy(1), cache, self.cfg)
        self.assertEqual(len(seen), count)                      # a rerun judges nothing new

    def test_arms_never_see_the_future_or_their_own_conversation(self):
        held = holdout_set(self.pairs, 10, 7)
        from retrieval.evaluate import find_examples
        for arm in default_arms():
            for p in held:
                for h in find_examples(self.backend, arm, p.conv, p.replied_at).hits:
                    self.assertLess(h.pair.replied_at, p.replied_at)
                    self.assertNotEqual(h.pair.conv, p.conv)

    def test_a_new_arm_is_one_entry(self):
        held = holdout_set(self.pairs, 6, 7)
        reverse = Arm("reversed", SearchOptions(k=4), rerank=lambda q, hits: list(reversed(hits)))
        rows = retrieval_compare(self.backend, [reverse], held, StandInRelevanceJudge(1), RatingCache(), self.cfg)
        self.assertEqual(rows[0].arm, "reversed")


class ReplayTests(Fixture):
    def cases(self):
        held = holdout_set(self.pairs, 10, 7)
        arms = [Arm(BASELINE, None)] + default_arms()
        return generate_cases(self.backend, arms, held, StandInDrafter(1)), arms

    def test_baseline_prompt_has_no_examples_and_arms_have_them(self):
        seen = []

        class Spy(StandInDrafter):
            def draft(self, prompt, key):
                seen.append(("PAST ANSWERS FOR REFERENCE" in prompt, key))
                return super().draft(prompt, key)

        held = holdout_set(self.pairs, 3, 7)
        generate_cases(self.backend, [Arm(BASELINE, None), default_arms()[2]], held, Spy(1))
        self.assertEqual([flag for flag, _ in seen[::2]], [False] * len(held))

    def test_replay_does_not_see_what_happened_next(self):
        p = holdout_set(self.pairs, 1, 7)[0]
        seen = []

        class Spy(StandInDrafter):
            def draft(self, prompt, key):
                seen.append(prompt)
                return super().draft(prompt, key)

        generate_cases(self.backend, [Arm(BASELINE, None)], [p], Spy(1))
        later = [m.text for m in self.messages if m.conv == p.conv and m.ts >= p.replied_at]
        for text in later:
            self.assertNotIn(f"Shop: {text}", seen[0])
        self.assertNotIn(p.reply.splitlines()[0], seen[0].split("CONVERSATION SO FAR")[1])

    def test_judges_get_fresh_shuffles_and_scores_cover_every_arm(self):
        cases, arms = self.cases()
        j1, j2 = StandInDraftJudge("j1", 1), StandInDraftJudge("j2", 2)
        self.assertEqual(score_cases(cases, j1, 7), 0)
        self.assertEqual(score_cases(cases, j2, 7), 0)
        self.assertEqual(len(usable(cases, "j1", "j2")), len(cases))
        for c in cases:
            self.assertEqual(set(c.verdicts["j1"]), {a.name for a in arms})
        rows = replay_stats(cases, "j1", [a.name for a in arms], self.cfg)
        base = rows[0]
        self.assertIsNone(base.wins)
        for r in rows[1:]:
            self.assertEqual(r.wins + r.losses + r.ties, len(cases))
            self.assertTrue(0 <= r.p_value <= 1)
            self.assertLessEqual(r.latency_p50, r.latency_p95)
        self.assertGreater(rows[1].tokens_in, 0)
        kappas = agreement(cases, "j1", "j2")
        self.assertEqual(len(kappas), 1 + len(JUDGED_RULES))

    def test_a_judge_failure_is_counted_and_the_case_left_out(self):
        from retrieval.judges import JudgeError

        class Failing(StandInDraftJudge):
            def judge(self, case):
                raise JudgeError("bad answer")

        cases, _ = self.cases()
        self.assertEqual(score_cases(cases, Failing("f", 1), 7), len(cases))
        self.assertEqual(usable(cases, "f"), [])


class WholeRunTests(Fixture):
    def test_full_run_and_report(self):
        relevance, drafter, judges = stand_ins(7)
        run = evaluate_log(self.messages, self.emb, self.cfg, relevance, drafter, judges)
        text = render(run, stand_in=True)
        self.assertIn("Stand-in run", text)
        for heading in ("## A. Retrieval alone", "## B. Replay", "## C. Agreement", "## D. Checklist"):
            self.assertIn(heading, text)
        self.assertNotIn("\u2014", text)
        again = evaluate_log(self.messages, self.emb, self.cfg, *stand_ins(7))
        self.assertEqual(render(again, stand_in=True), text)      # seeded everything: a rerun is identical

    def test_report_without_stand_ins_has_no_banner(self):
        run = evaluate_log(self.messages, self.emb, self.cfg, *stand_ins(7))
        self.assertNotIn("Stand-in run", render(run, stand_in=False))


class ChecklistTests(unittest.TestCase):
    def test_code_rules(self):
        flags = code_flags("Sorry! Is it broken? Did it arrive? Or did it? Check https://example.com now. Sure. Ok. \U0001F600")
        self.assertTrue(all(flags.values()))
        clean = code_flags("We will send a replacement tomorrow.")
        self.assertFalse(any(clean.values()))
        self.assertEqual(sentence_count("One. Two! Three? Four"), 4)
        self.assertFalse(has_emoji("20\u00b0 and Acme\u2122"))
        self.assertTrue(has_emoji("so good \u2764"))
        self.assertEqual(sentence_count("Just one sentence"), 1)
        self.assertTrue(code_flags("a. b. c. d.", CodeRules(max_sentences=3))["too_many_sentences"])

    @staticmethod
    def verdicts(flags_by_rule, n=4):
        return [DraftVerdict(3, 3, {r: flags_by_rule.get(r, [False] * n)[i] for r in JUDGED_RULES}) for i in range(n)]

    def test_judged_rule_counts_only_with_enough_kappa_and_both_judges(self):
        # makes_up_details: judges agree (kappa 1). pushy_tone: judges disagree on every draft (kappa -1).
        texts = {"base": ["Fine reply.", "Fine reply.", "Fine reply.", "Fine reply."],
                 "arm": ["Fine reply.", "Fine reply.", "Fine reply.", "Fine reply."]}
        a_flags = {"makes_up_details": [False, True, False, True], "pushy_tone": [True, False, True, False]}
        b_flags = {"makes_up_details": [False, True, False, True], "pushy_tone": [False, True, False, True]}
        first = {"base": self.verdicts({}), "arm": self.verdicts(a_flags)}
        second = {"base": self.verdicts({}), "arm": self.verdicts(b_flags)}
        result = analyse(texts, first, second, "base", min_kappa=0.6)
        by_rule = {r.rule: r for r in result.rules}
        self.assertTrue(by_rule["makes_up_details"].counted)
        self.assertFalse(by_rule["pushy_tone"].counted)
        self.assertEqual(by_rule["makes_up_details"].broken["arm"], 2)
        arm = next(a for a in result.arms if a.arm == "arm")
        self.assertEqual((arm.breaking, arm.only_arm, arm.only_baseline), (2, 2, 0))
        self.assertAlmostEqual(arm.p_value, 0.5)             # exact McNemar on 2 against 0

    def test_code_rules_always_count(self):
        texts = {"base": ["Fine reply."] * 3, "arm": ["Wow!", "Fine reply.", "Great!"]}
        v = {a: self.verdicts({}, 3) for a in texts}
        result = analyse(texts, v, v, "base", min_kappa=0.99)
        arm = next(a for a in result.arms if a.arm == "arm")
        self.assertEqual(arm.breaking, 2)


if __name__ == "__main__":
    unittest.main()
