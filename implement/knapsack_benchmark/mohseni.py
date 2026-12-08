"""Run the local copula-QAOA statevector demo on the canonical 0–1 input."""

from __future__ import annotations

from ..Mohseni.copula_qaoa import Knapsack, run as run_copula
from .contract import Knapsack01


def run(problem: Knapsack01, options: dict) -> list[dict]:
    unknown = options.keys() - {"depth", "grid", "steepness"}
    if unknown:
        raise ValueError(f"Unknown Mohseni options: {', '.join(sorted(unknown))}")
    depth = options.get("depth", 1)
    grid = options.get("grid", 41)
    steepness = options.get("steepness", 8.0)
    if type(depth) is not int or not 0 <= depth <= 5:
        raise ValueError("Mohseni depth must be an integer from 0 to 5")
    if type(grid) is not int or not 2 <= grid <= 129:
        raise ValueError("Mohseni grid must be an integer from 2 to 129")
    try:
        native = Knapsack(problem.weights, problem.values, problem.capacity, steepness)
    except OverflowError as error:
        raise ValueError("Mohseni steepness must be a finite nonnegative number") from error
    result, _ = run_copula(native, depth, grid)
    if result["exact_optimum"]["value"] != problem.optimal_value:
        raise ValueError("Mohseni optimum differs from the original knapsack optimum")

    variants = []
    if depth == 0:
        variants.append(("product_warm_start", None, [], result["warm_start"]))
    for mixer in result["mixers"]:
        theta = mixer["theta"]
        variant = "copula_theta_neg1" if theta == -1 else "copula_theta_0"
        angles = [[layer["beta"], layer["gamma"]] for layer in mixer["layers"]]
        variants.append((variant, theta, angles, mixer["layers"][-1]))

    return [{
        "variant": variant,
        "p_retained": 1.0,
        "p_feasible_given_retained": metrics["feasible_probability"],
        "p_opt_given_retained": metrics["optimal_probability"],
        "p90_given_retained": metrics["near_optimal_probability"],
        "expected_feasible_value_given_retained": metrics["feasible_reward"],
        "parameters": {
            "encoding": "knapsack_01",
            "depth": depth,
            "grid": grid,
            "steepness": steepness,
            "theta": theta,
            "angles_beta_gamma": angles,
        },
        "details": {
            "grid_evaluations": depth * grid**2,
            "feasible_reward": metrics["feasible_reward"],
            "conditional_ratio": metrics["conditional_ratio"],
            "exact_optimum": result["exact_optimum"],
            "lazy_greedy": result["lazy_greedy"],
            "warm_start_marginals": result["warm_start_marginals"],
            "ring_edges_zero_based": result["ring_edges_zero_based"],
        },
    } for variant, theta, angles, metrics in variants]
