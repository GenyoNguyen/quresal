from itertools import product
import unittest

import numpy as np

from .qtg import Knapsack, evaluate, evolve, make_qtg, optimize


class QTGTest(unittest.TestCase):
    def test_tree_matches_feasible_set_and_branch_probabilities(self) -> None:
        problem = Knapsack((3, 2, 1), (4, 2, 1), 3)
        support = make_qtg(problem, bias=2)
        expected_masks = {
            sum(bit << i for i, bit in enumerate(bits))
            for bits in product((0, 1), repeat=3)
            if sum(w * bit for w, bit in zip(problem.weights, bits)) <= problem.capacity
        }
        self.assertEqual(set(support.masks.tolist()), expected_masks)
        self.assertEqual(support.greedy_mask, 1)
        self.assertEqual(support.order, (0, 1, 2))
        probabilities = dict(zip(support.masks.tolist(), support.initial**2))
        for mask, expected in {0: 9 / 64, 1: 3 / 4, 2: 3 / 64, 4: 3 / 64, 6: 1 / 64}.items():
            self.assertAlmostEqual(probabilities[mask], expected)

    def test_unbiased_tree_and_uniform_feasible_have_different_leaves(self) -> None:
        problem = Knapsack((3, 2, 1), (4, 2, 1), 3)
        tree = make_qtg(problem, bias=0)
        uniform = make_qtg(problem, uniform_feasible=True)
        np.testing.assert_array_equal(tree.masks, uniform.masks)
        self.assertAlmostEqual(evaluate(tree, tree.initial).p_optimal, 1 / 2)
        self.assertAlmostEqual(evaluate(uniform, uniform.initial).p_optimal, 1 / 5)

    def test_rank_one_evolution_matches_full_matrix_and_preserves_feasibility(self) -> None:
        problem = Knapsack((3, 2, 1), (4, 2, 1), 3)
        support = make_qtg(problem)
        initial = np.zeros(8)
        initial[support.masks] = support.initial
        projector = np.outer(initial, initial)
        profits = np.array([sum(v for i, v in enumerate(problem.values) if mask & (1 << i)) for mask in range(8)])
        angles = [(0.37, 0.91), (1.19, 0.42)]
        dense = initial.astype(complex)
        for gamma, beta in angles:
            matrix = np.eye(8) + (np.exp(-1j * beta) - 1) * projector
            dense = matrix @ np.diag(np.exp(-1j * gamma * profits)) @ dense
        np.testing.assert_allclose(evolve(support, angles), dense[support.masks], atol=1e-14)
        infeasible = sorted(set(range(8)) - set(support.masks.tolist()))
        np.testing.assert_array_equal(dense[infeasible], 0.0)
        self.assertAlmostEqual(float(np.linalg.norm(dense)), 1.0)

    def test_optimizer_retains_grid_candidate_and_accounts_for_evaluations(self) -> None:
        support = make_qtg(Knapsack((3, 2, 2), (5, 3, 3), 4))
        result = optimize(support, depth=2, grid=8, eval_budget=100)
        self.assertGreaterEqual(result.metrics.expected_value, evaluate(support, support.initial).expected_value)
        self.assertAlmostEqual(result.metrics.p_feasible, 1.0)
        self.assertEqual(result.angles.shape, (2, 2))
        self.assertEqual(result.grid_evaluations, 2 * 8**2)
        self.assertLessEqual(result.optimizer_evaluations, 200)


if __name__ == "__main__":
    unittest.main()
