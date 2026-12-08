"""Run the local QTG-based AAM-QAOA demo on the canonical 0–1 input."""

from __future__ import annotations

from ..Christiansen.demo.qtg import Knapsack, make_qtg, optimize
from .contract import Knapsack01


def run(problem: Knapsack01, options: dict) -> list[dict]:
    defaults = {
        "depth": 1, "grid": 24, "eval_budget": 1_000, "restarts": 0, "seed": 7,
    }
    unknown = options.keys() - defaults.keys() - {"bias", "max_states", "uniform_feasible"}
    if unknown:
        raise ValueError(f"Unknown Christiansen options: {', '.join(sorted(unknown))}")

    fit_settings = {key: options.get(key, default) for key, default in defaults.items()}
    bias = options.get("bias", 2)
    max_states = options.get("max_states", 262_144)
    uniform_feasible = options.get("uniform_feasible", False)
    if type(uniform_feasible) is not bool:
        raise ValueError("Christiansen uniform_feasible must be a boolean")
    for name, minimum in (("depth", 0), ("grid", 2), ("eval_budget", 1), ("restarts", 0), ("seed", 0)):
        if type(fit_settings[name]) is not int or fit_settings[name] < minimum:
            raise ValueError(f"Christiansen {name} must be an integer >= {minimum}")

    native = Knapsack(problem.weights, problem.values, problem.capacity)
    support = make_qtg(native, bias, uniform_feasible=uniform_feasible, max_states=max_states)
    if support.optimum != problem.optimal_value:
        raise ValueError("Christiansen optimum differs from the original knapsack optimum")
    fit = optimize(support, **fit_settings)
    metrics = fit.metrics
    probabilities = fit.state.real**2 + fit.state.imag**2
    target = (9 * problem.optimal_value + 9) // 10

    return [{
        "variant": "grover_uniform_feasible" if uniform_feasible else "qtg_aam",
        "p_retained": 1.0,
        "p_feasible_given_retained": metrics.p_feasible,
        "p_opt_given_retained": metrics.p_optimal,
        "expected_feasible_value_given_retained": float(metrics.expected_value / metrics.p_feasible),
        "p90_given_retained": float(probabilities[support.values >= target].sum() / metrics.p_feasible),
        "parameters": {
            **fit_settings,
            "encoding": "knapsack_01",
            "bias": None if uniform_feasible else bias,
            "uniform_feasible": uniform_feasible,
            "max_states": max_states,
            "angles_gamma_beta": fit.angles.tolist(),
        },
        "details": {
            "support_size": len(support.masks),
            "greedy_value": support.greedy_value,
            "traversal_order_zero_based": list(support.order),
            "expected_value": metrics.expected_value,
            "approximation_ratio": metrics.approximation_ratio,
            "p_beat_greedy": metrics.p_beat_greedy,
            "grid_evaluations": fit.grid_evaluations,
            "optimizer_evaluations": fit.optimizer_evaluations,
        },
    }]
