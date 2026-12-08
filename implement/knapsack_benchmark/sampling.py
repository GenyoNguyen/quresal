"""Compare frozen samplers at the same number of independent output attempts."""

from __future__ import annotations

import math

from .contract import Knapsack01


IDENTITY_FIELDS = (
    "instance_id", "run_id", "method", "variant", "solver_type", "encoding", "depth", "seed",
    "training_evaluations", "training_group", "worker_wall_seconds",
    "p_retained", "p_feasible", "p_opt_per_attempt",
)


def uniform_references(problem: Knapsack01) -> tuple[tuple[float, float], tuple[float, float]]:
    """Count feasible masks and optimal masks by original total weight."""
    # Each weight stores all mask counts, the best value, and the number of
    # masks tied at that best value. Dropped overweight masks cannot recover.
    states = {0: (1, 0, 1)}
    for weight, value in zip(problem.weights, problem.values, strict=True):
        combined = states.copy()
        for used, (count, best, ties) in states.items():
            total = used + weight
            if total > problem.capacity:
                continue
            previous_count, previous_best, previous_ties = combined.get(total, (0, -1, 0))
            candidate = best + value
            if candidate > previous_best:
                combined[total] = (previous_count + count, candidate, ties)
            elif candidate == previous_best:
                combined[total] = (previous_count + count, candidate, previous_ties + ties)
            else:
                combined[total] = (previous_count + count, previous_best, previous_ties)
        states = combined
    feasible = sum(count for count, _, _ in states.values())
    optimal = sum(ties for _, best, ties in states.values() if best == problem.optimal_value)
    total = 1 << len(problem.weights)
    return (feasible / total, optimal / total), (1.0, optimal / feasible)


def sample_projection(row: dict, attempts: int) -> dict:
    p_opt = row["p_opt_per_attempt"]
    hit = 1.0 if p_opt == 1 else -math.expm1(attempts * math.log1p(-p_opt))
    return {
        **{key: row.get(key) for key in IDENTITY_FIELDS},
        "evaluation_attempts": attempts,
        "expected_feasible_attempts": attempts * row["p_feasible"],
        "p_at_least_one_optimum": hit,
    }


def comparison_rows(
    instances: list[tuple[str, Knapsack01]], results: list[dict], attempts: list[int]
) -> list[dict]:
    samplers = [row for row in results if row["solver_type"] == "quantum_simulation"]
    tested = {row["instance_id"] for row in samplers}
    rows = []
    for instance_id, problem in instances:
        if instance_id not in tested:
            continue
        for variant, (p_feasible, p_opt) in zip(
            ("uniform_bits", "uniform_feasible"),
            uniform_references(problem),
            strict=True,
        ):
            reference = {
                "instance_id": instance_id, "run_id": variant, "method": "reference",
                "variant": variant, "solver_type": "analytic_reference", "encoding": "knapsack_01",
                "p_retained": 1.0, "p_feasible": p_feasible, "p_opt_per_attempt": p_opt,
            }
            rows.extend(sample_projection(reference, budget) for budget in attempts)
    rows.extend(sample_projection(row, budget) for row in samplers for budget in attempts)
    return rows
