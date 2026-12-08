"""Small ideal LR-QAOA demo of van den Heuvel et al., arXiv:2611.06797v1.

From this directory, run `python van_den_heuvel_demo.py --instance example.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import InitVar, dataclass
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np

if __package__:
    from .qubo_core import QUBO, bounded_weights, qaoa_probabilities
else:
    from qubo_core import QUBO, bounded_weights, qaoa_probabilities


PENALTY_MARGIN = Fraction(1001, 1000)
MAX_QUBITS = 20


@dataclass(frozen=True)
class Knapsack:
    weights: tuple[int, ...]
    values: tuple[int, ...]
    capacity: int
    full_slack_limit: InitVar[int] = MAX_QUBITS

    def __post_init__(self, full_slack_limit: int) -> None:
        if not self.weights or len(self.weights) != len(self.values):
            raise ValueError("weights and values must have the same nonzero length")
        if any(type(x) is not int or x <= 0 for x in (*self.weights, *self.values, self.capacity)):
            raise ValueError("weights, values and capacity must be positive integers")
        if max(self.weights) >= self.capacity or sum(self.weights) <= self.capacity:
            raise ValueError("the paper assumes every item is lighter than capacity and all items together exceed it")
        full_width = len(self.weights) + self.capacity.bit_length()
        if full_width > full_slack_limit:
            raise ValueError(f"full-slack encoding needs {full_width} bits, above the {full_slack_limit}-bit demo limit")
        if sum(self.values) > np.iinfo(np.int64).max:
            raise ValueError("total value exceeds the demo's int64 range")


@dataclass(frozen=True)
class Formulation:
    name: str
    target: int
    penalty: Fraction
    slack_max: int

    def build_qubo(self, problem: Knapsack) -> QUBO:
        slack = bounded_weights(self.slack_max)
        coefficients = (*problem.weights, *slack)
        values = (*problem.values, *(0 for _ in slack))
        variables = tuple(f"x_{i + 1}" for i in range(len(problem.weights)))
        variables += tuple(f"s_{i}" for i in range(len(slack)))
        penalty = float(self.penalty)
        # E = -V + penalty * (sum_i a_i bit_i - target)^2, with bit_i^2 = bit_i.
        linear = [penalty * a * (a - 2 * self.target) - v for a, v in zip(coefficients, values)]
        quadratic = {
            (i, j): 2 * penalty * coefficients[i] * coefficients[j]
            for i, j in combinations(range(len(coefficients)), 2)
        }
        return QUBO(variables, linear, quadratic, penalty * self.target**2)


def greedy_tail(problem: Knapsack, order: list[int]) -> list[int]:
    """Return everything from the first item that does not fit onward."""
    load = 0
    for position, item in enumerate(order):
        load += problem.weights[item]
        if load > problem.capacity:
            return order[position:]
    raise ValueError("all items fit")


def formulations(problem: Knapsack):
    items = range(len(problem.weights))
    value_order = sorted(items, key=lambda i: (-problem.values[i], problem.weights[i]))
    weight_order = sorted(items, key=lambda i: (problem.weights[i], -problem.values[i]))
    value_tail = greedy_tail(problem, value_order)
    weight_tail = greedy_tail(problem, weight_order)
    stopped_value = problem.values[value_tail[0]]
    tail_min_weight = min(problem.weights[i] for i in value_tail)
    tail_max_value = max(problem.values[i] for i in weight_tail)
    largest_weight = max(problem.weights)
    conventional = PENALTY_MARGIN * max(problem.values)
    smaller = PENALTY_MARGIN * stopped_value
    yield Formulation("full / v_max", problem.capacity, conventional, problem.capacity)
    yield Formulation("full / v_s", problem.capacity, smaller, problem.capacity)
    yield Formulation("reduced / v_max", problem.capacity, conventional, largest_weight - 1)
    yield Formulation("reduced / v_s", problem.capacity, smaller, largest_weight - 1)
    for target in range(problem.capacity - largest_weight + 1, problem.capacity + 1):
        unused = problem.capacity - target
        # Eq. (19) increases up to the continuous maximum, then decreases.
        left = max(1, (unused + 1 - tail_min_weight) // tail_min_weight)
        value_bound = max(
            Fraction(k * stopped_value, (unused + 1 + (k - 1) * tail_min_weight) ** 2)
            for k in (left, left + 1)
        )
        weight_bound = Fraction(tail_max_value, (unused + 1) ** 2)  # Eq. (21)
        yield Formulation("slackless", target, PENALTY_MARGIN * min(value_bound, weight_bound), 0)


def decision_totals(problem: Knapsack) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(1 << len(problem.weights), dtype=np.int64)
    weights = np.zeros_like(indices)
    values = np.zeros_like(indices)
    for i, (weight, value) in enumerate(zip(problem.weights, problem.values)):
        picked = (indices >> i) & 1
        weights += weight * picked
        values += value * picked
    return weights, values


def lr_probabilities(qubo: QUBO, energies: np.ndarray, depth: int, *, mixer_sign: int = -1) -> np.ndarray:
    """Return LR-QAOA probabilities with mixer exp(mixer_sign * i * beta * sum(X))."""
    if type(depth) is not int or depth < 0:
        raise ValueError("depth must be a nonnegative integer")
    fields, couplers, _ = qubo.to_ising()
    # The workspace uses s=2x-1. Reversing s changes the field signs, not their magnitudes.
    scale = max(abs(coefficient) for coefficient in (*fields, *couplers.values())) or 1.0
    gammas = [layer / depth for layer in range(1, depth + 1)]
    betas = [-mixer_sign * (1 - layer / depth) for layer in range(depth)]
    return qaoa_probabilities((energies - energies.min()) / scale, qubo.n_variables, gammas, betas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=10, help="number of LR-QAOA layers")
    parser.add_argument("--instance", type=Path, help='JSON with "weights", "values", and "capacity"')
    args = parser.parse_args()
    try:
        instance = {"weights": (4, 4, 3), "values": (15, 13, 5), "capacity": 10}
        if args.instance:
            instance = json.loads(args.instance.read_text(encoding="utf-8"))
        problem = Knapsack(tuple(instance["weights"]), tuple(instance["values"]), instance["capacity"])
        if args.depth < 0:
            raise ValueError("depth must be a nonnegative integer")
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    weights, values = decision_totals(problem)
    feasible = weights <= problem.capacity
    optimum = int(values[feasible].max())
    optimal = feasible & (values == optimum)
    decision_count = len(weights)
    target_successes = []

    print(f"Capacity {problem.capacity} | exact optimum {optimum} | ideal LR-QAOA p={args.depth}")
    print(f"{'Formulation':<19} {'Target':>6} {'Bits':>4} {'Penalty':>11} {'QUBO min x':>12} {'P_F (%)':>11} {'P_* (%)':>11}")
    for case in formulations(problem):
        qubo = case.build_qubo(problem)
        energies = qubo.energies()
        decision = int(energies.argmin()) % decision_count
        bits = "".join(str((decision >> i) & 1) for i in range(len(problem.weights)))
        probabilities = lr_probabilities(qubo, energies, args.depth).reshape(-1, decision_count).sum(axis=0)
        feasible_probability = float(probabilities[feasible].sum())
        optimal_probability = float(probabilities[optimal].sum())
        if case.name == "slackless":
            target_successes.append(optimal_probability)
        print(
            f"{case.name:<19} {case.target:>6} {qubo.n_variables:>4} {float(case.penalty):>11.6g} "
            f"{bits:>12} {100 * feasible_probability:>11.6g} {100 * optimal_probability:>11.6g}"
        )
    print(f"Slackless mean P_* over targets: {100 * math.fsum(target_successes) / len(target_successes):.6g}%")


if __name__ == "__main__":
    main()
