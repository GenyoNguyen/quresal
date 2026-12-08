"""Regression tests for the single-capacity Pawlewicz MCKP solver."""

import unittest
from itertools import product
from random import Random

from pawlewicz import solve


def exhaustive_value(groups, capacity, selective):
    options = [[*group, (0, 0)] if selective else group for group in groups]
    return max(
        (sum(value for _, value in selection)
         for selection in product(*options)
         if sum(weight for weight, _ in selection) <= capacity),
        default=None,
    )


class PawlewiczTests(unittest.TestCase):
    def test_non_hull_item_and_over_capacity_prefix(self):
        # Switching the first class adds 5 before switching the second removes 4.
        groups = [[(0, 0), (5, 14), (6, 18)], [(0, 0), (4, 13)]]
        result = solve(groups, 5)
        self.assertEqual((result.anchor_weight, result.anchor_profit), (4, 13))
        self.assertEqual((result.weight, result.profit, result.choices), (5, 14, (1, 0)))

    def test_equal_slope_cutoff(self):
        # The first slope-2 increment does not fit. The second does.
        # The slope-1.5 increment is left for the repair despite fitting the anchor.
        groups = [[(0, 0), (6, 12)], [(0, 0), (3, 6)], [(0, 0), (2, 3)]]
        result = solve(groups, 5)
        self.assertEqual((result.anchor_weight, result.anchor_profit), (3, 6))
        self.assertEqual((result.profit, result.choices), (9, (0, 1, 1)))

    def test_top_candidates_keep_both_delta_signs(self):
        groups = [[(0, 0), (2, 10)]] * 20 + [[(0, 0), (1, 4), (2, 9)]]
        result = solve(groups, 21)
        self.assertEqual((result.profit, result.weight), (104, 21))
        self.assertEqual((result.w_max, result.candidate_changes), (2, 22))
        # Four candidates each for delta -2 and +2, one for +1.
        self.assertEqual(result.retained_changes, 9)
        self.assertLessEqual(result.peak_states, 2 * result.window + 1)

    def test_selective_skips_preserve_original_indices(self):
        groups = [[], [(3, 8), (0, -1), (2, 5)], [(0, -10), (2, 4)]]
        result = solve(groups, 3, selective=True)
        self.assertEqual((result.profit, result.weight), (8, 3))
        self.assertEqual(result.choices, (None, 0, None))

    def test_zero_and_unit_width_with_large_offsets(self):
        base = 10**30
        groups = [[(base, -3), (base, -2)], [(base, -4), (base + 1, 2)]]
        result = solve(groups, 2 * base)
        self.assertEqual((result.profit, result.choices, result.window), (-6, (1, 0), 0))
        self.assertEqual(solve(groups, 2 * base + 1).profit, 0)
        self.assertEqual(solve([], 0).choices, ())
        self.assertEqual(solve([[(0, -3), (0, -2)]], 0).profit, -2)

    def test_invalid_and_infeasible_input(self):
        for groups, capacity in (
            ([[]], 0), ([[(2, 1)]], 1), ([[(0, 1)]], -1),
            ([[(0, 1)]], 2.5), ([[(-1, 3)]], 0), ([[(True, 2)]], 1),
            ([[(0, 1.5)]], 3),
        ):
            with self.subTest(groups=groups, capacity=capacity):
                with self.assertRaises(ValueError):
                    solve(groups, capacity)

    def test_seeded_instances_against_exhaustive_enumeration(self):
        for seed in range(192):
            rng = Random(seed)
            groups = [
                [(rng.randrange(10), rng.randrange(-8, 24)) for _ in range(rng.randint(1, 5))]
                for _ in range(rng.randint(1, 5))
            ]
            capacity = rng.randrange(28)
            for selective in (False, True):
                with self.subTest(seed=seed, selective=selective):
                    expected = exhaustive_value(groups, capacity, selective)
                    if expected is None:
                        with self.assertRaises(ValueError):
                            solve(groups, capacity, selective=selective)
                        continue

                    result = solve(groups, capacity, selective=selective)
                    self.assertEqual(result.profit, expected)
                    self.assertEqual(len(result.choices), len(groups))
                    weight = value = 0
                    for group, index in zip(groups, result.choices, strict=True):
                        if index is None:
                            self.assertTrue(selective)
                            continue
                        self.assertTrue(0 <= index < len(group))
                        weight += group[index][0]
                        value += group[index][1]
                    self.assertEqual((weight, value), (result.weight, expected))
                    self.assertLessEqual(weight, capacity)

                    value_only = solve(groups, capacity, selective=selective, value_only=True)
                    self.assertEqual(value_only.profit, expected)
                    self.assertIsNone(value_only.choices)


if __name__ == "__main__":
    unittest.main()
