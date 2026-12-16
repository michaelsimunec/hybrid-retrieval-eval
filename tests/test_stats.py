import math
import unittest

from retrieval.stats import bootstrap_ci, cohen_kappa, mcnemar_exact, mean, percentile, sign_test


class StatsTests(unittest.TestCase):
    def test_sign_test_hand_computed(self):
        # 8 wins, 2 losses: P(X <= 2) = (1 + 10 + 45) / 1024, doubled
        self.assertAlmostEqual(sign_test(8, 2), 112 / 1024)
        self.assertAlmostEqual(sign_test(2, 8), 112 / 1024)

    def test_sign_test_edges(self):
        self.assertEqual(sign_test(0, 0), 1.0)
        self.assertEqual(sign_test(5, 5), 1.0)
        self.assertAlmostEqual(sign_test(6, 0), 2 / 64)

    def test_mcnemar_hand_computed(self):
        # discordant 1 and 5: P(X <= 1) = (1 + 6) / 64, doubled
        self.assertAlmostEqual(mcnemar_exact(1, 5), 14 / 64)

    def test_kappa_hand_computed(self):
        # 20 both yes, 5 only A, 10 only B, 15 both no: po 0.7, chance 0.5, kappa 0.4
        a = [True] * 20 + [True] * 5 + [False] * 10 + [False] * 15
        b = [True] * 20 + [False] * 5 + [True] * 10 + [False] * 15
        self.assertAlmostEqual(cohen_kappa(a, b), 0.4)

    def test_kappa_perfect_and_degenerate(self):
        self.assertAlmostEqual(cohen_kappa([True, False, True], [True, False, True]), 1.0)
        # identical calls on every item: chance agreement is total, reported as full agreement
        self.assertEqual(cohen_kappa([True, True], [True, True]), 1.0)
        self.assertEqual(cohen_kappa([False, False, False], [False, False, False]), 1.0)
        self.assertTrue(math.isnan(cohen_kappa([], [])))
        with self.assertRaises(ValueError):
            cohen_kappa([True], [True, False])

    def test_percentile(self):
        values = [1, 2, 3, 4, 5]
        self.assertEqual(percentile(values, 50), 3)
        self.assertAlmostEqual(percentile(values, 95), 4.8)
        self.assertEqual(percentile([7], 95), 7)

    def test_bootstrap_is_seeded_and_brackets_the_mean(self):
        values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
        lo, hi = bootstrap_ci(values, resamples=500, seed=3)
        self.assertEqual((lo, hi), bootstrap_ci(values, resamples=500, seed=3))
        self.assertLessEqual(lo, mean(values))
        self.assertGreaterEqual(hi, mean(values))
        self.assertEqual(bootstrap_ci([2.0, 2.0, 2.0], resamples=50), (2.0, 2.0))


if __name__ == "__main__":
    unittest.main()
