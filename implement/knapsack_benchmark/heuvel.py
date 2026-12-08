"""Adapt the van den Heuvel LR-QAOA demo to the shared probability contract."""

from __future__ import annotations

import math

from ..Heuvel.van_den_heuvel_demo import (
    Knapsack,
    decision_totals,
    formulations,
    lr_probabilities,
)


VARIANTS = {
    "full / v_max": "full_vmax",
    "full / v_s": "full_vs",
    "reduced / v_max": "reduced_vmax",
    "reduced / v_s": "reduced_vs",
}


def run(problem, options: dict) -> list[dict]:
    """Return one row per slack encoding and one row for the chosen slackless policy."""
    unknown = options.keys() - {"depth", "slackless_target"}
    if unknown:
        raise ValueError(f"Heuvel does not support option(s): {', '.join(sorted(unknown))}")
    depth = options.get("depth", 1)
    if type(depth) is not int or depth < 0:
        raise ValueError("Heuvel depth must be a nonnegative integer")
    native_problem = Knapsack(problem.weights, problem.values, problem.capacity)
    first_target = native_problem.capacity - max(native_problem.weights) + 1
    target = options.get("slackless_target")
    if target is not None and (
        type(target) is not int or not first_target <= target <= native_problem.capacity
    ):
        raise ValueError(
            f"Heuvel slackless_target must be an integer in "
            f"[{first_target}, {native_problem.capacity}]"
        )

    weights, values = decision_totals(native_problem)
    feasible = weights <= native_problem.capacity
    optimal = feasible & (values == problem.optimal_value)
    near_optimal = feasible & (values >= (9 * problem.optimal_value + 9) // 10)
    feasible_values = values[feasible]
    if int(feasible_values.max()) != problem.optimal_value:
        raise ValueError("Heuvel instance does not agree with the shared optimum")

    rows = []
    slackless_targets = []
    for case in formulations(native_problem):
        is_slackless = case.name == "slackless"
        if is_slackless and target is not None and case.target != target:
            continue
        qubo = case.build_qubo(native_problem)
        probabilities = lr_probabilities(qubo, qubo.energies(), depth)
        # Decision bits are lower bits. Sum over every assignment of the slack bits.
        decision_probabilities = probabilities.reshape(-1, len(weights)).sum(axis=0)
        feasible_probabilities = decision_probabilities[feasible]
        outcomes = {
            "p_feasible_given_retained": float(feasible_probabilities.sum()),
            "p_opt_given_retained": float(decision_probabilities[optimal].sum()),
            "p90_given_retained": float(decision_probabilities[near_optimal].sum()),
            "expected_feasible_value_given_retained": float(feasible_probabilities @ feasible_values),
        }
        details = {
            "target": case.target,
            "penalty": float(case.penalty),
            "binary_variables": qubo.n_variables,
            "slack_variables": qubo.n_variables - len(native_problem.weights),
        }
        if is_slackless:
            slackless_targets.append({**details, **outcomes})
            if target is not None:
                break
        else:
            rows.append({
                "variant": VARIANTS[case.name],
                "p_retained": 1.0,
                **outcomes,
                "parameters": {"depth": depth, "slack_max": case.slack_max},
                "details": details,
            })

    policy = "uniform" if target is None else "fixed"
    count = len(slackless_targets)
    for result in slackless_targets:
        result["target_probability"] = 1 / count
    rows.append({
        "variant": f"slackless_{policy}",
        "p_retained": 1.0,
        **{metric: math.fsum(row[metric] for row in slackless_targets) / count for metric in outcomes},
        "parameters": {"depth": depth, "target_policy": policy, "slackless_target": target},
        "details": {"targets": slackless_targets},
    })
    return rows
