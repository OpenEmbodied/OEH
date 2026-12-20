"""The paired score statistics equal a brute-force enumeration of every sign assignment, and are reproducible."""

from itertools import product
import random
import unittest

from oeh_eval.paired import bootstrap_mean_ci, sign_flip, wilcoxon_signed_rank


def brute_sign_flip(differences):
    nonzero = [d for d in differences if abs(d) > 1e-9]
    observed = abs(sum(nonzero))
    hits = sum(abs(sum(s * d for s, d in zip(signs, nonzero))) >= observed - 1e-9
               for signs in product((1, -1), repeat=len(nonzero)))
    return hits / 2 ** len(nonzero)


def brute_wilcoxon(differences):
    nonzero = [d for d in differences if abs(d) > 1e-9]
    magnitudes = sorted(abs(d) for d in nonzero)
    def rank(value):  # average rank of a magnitude among ties
        positions = [i + 1 for i, m in enumerate(magnitudes) if abs(m - value) <= 1e-9]
        return sum(positions) / len(positions)
    ranks = [rank(abs(d)) for d in nonzero]
    total = sum(ranks)
    observed = abs(sum(r for r, d in zip(ranks, nonzero) if d > 0) - total / 2)
    hits = sum(abs(sum(r for r, s in zip(ranks, signs) if s > 0) - total / 2) >= observed - 1e-9
               for signs in product((1, -1), repeat=len(nonzero)))
    return hits / 2 ** len(nonzero)


class PairedStatisticsTest(unittest.TestCase):
    def test_reference_values(self):
        self.assertEqual(sign_flip([1, 1, 1, 1, 1]), (2 / 32, "exact"))
        self.assertEqual(wilcoxon_signed_rank([1, 2, 3, 4, 5]), 2 / 32)
        self.assertEqual(sign_flip([0, 0]), (1.0, "exact"))
        self.assertEqual(wilcoxon_signed_rank([]), 1.0)

    def test_both_tests_equal_brute_force_on_score_grids_with_ties_and_zeros(self):
        rng = random.Random(7)
        grid = [0.0, 0.05, 0.15, 0.4, 0.55, 1.0]  # RoboDojo-like partial scores
        for trial in range(60):
            n = rng.randint(1, 13)
            differences = [rng.choice(grid) - rng.choice(grid) for _ in range(n)]
            with self.subTest(trial=trial, differences=differences):
                p, method = sign_flip(differences)
                self.assertEqual(method, "exact")
                self.assertAlmostEqual(p, brute_sign_flip(differences), places=12)
                self.assertAlmostEqual(wilcoxon_signed_rank(differences), brute_wilcoxon(differences), places=12)

    def test_off_grid_differences_fall_back_to_a_labelled_seeded_monte_carlo(self):
        differences = [1 / 3, 2 / 7, -1 / 11, 5 / 13, 1 / 17, 3 / 19]
        p, method = sign_flip(differences)
        self.assertTrue(method.startswith("Monte Carlo"))
        self.assertAlmostEqual(p, brute_sign_flip(differences), delta=0.01)
        self.assertEqual(sign_flip(differences), (p, method))  # seeded: the same tables every time

    def test_a_fifty_pair_grid_is_exact_and_quick(self):
        rng = random.Random(3)
        differences = [rng.choice([0.0, 0.05, 0.4, 1.0]) - rng.choice([0.0, 0.15, 1.0]) for _ in range(50)]
        p, method = sign_flip(differences)
        self.assertEqual(method, "exact")
        self.assertTrue(0 <= p <= 1)

    def test_the_bootstrap_interval_is_reproducible_and_brackets_the_mean(self):
        differences = [0.4, -0.15, 0.0, 1.0, 0.55, -0.4, 0.05, 0.0]
        low, high = bootstrap_mean_ci(differences)
        mean = sum(differences) / len(differences)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)
        self.assertEqual(bootstrap_mean_ci(differences), (low, high))
        self.assertIsNone(bootstrap_mean_ci([]))



class TaskBootstrapTest(unittest.TestCase):
    def test_whole_tasks_are_resampled_and_the_interval_is_reproducible(self):
        from oeh_eval.paired import task_bootstrap_mean_ci
        self.assertIsNone(task_bootstrap_mean_ci([]))
        # One task (or one pair) has no spread to resample: no interval, never a zero-width one (review P2-12).
        self.assertIsNone(task_bootstrap_mean_ci([[1, 0, 1, -1, 0]]))
        self.assertIsNone(bootstrap_mean_ci([0.4]))
        groups = [[1.0, 1.0, 0.8], [0.0, -0.2], [0.4, 0.6, 0.5, 0.5], [-0.5]]
        low, high = task_bootstrap_mean_ci(groups)
        self.assertEqual(task_bootstrap_mean_ci(groups), (low, high))
        case_low, case_high = bootstrap_mean_ci([value for group in groups for value in group])
        self.assertGreater(high - low, case_high - case_low)  # tasks differ: the task interval is wider


if __name__ == "__main__":
    unittest.main()
