"""Run Bucher QCE's IF+XY on equivalent LPs for the same 0–1 knapsack."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..BucherQCE.bucher_qce_demo import Sector, fit_schedule, load_lp
from .contract import Knapsack01
from .encodings import QCE_ENCODINGS, qce_item_variables, to_qce_lp as to_lp


def _verify_original(sector: Sector, problem: Knapsack01, encoding: str) -> None:
    """Check the decoded weight and value predicates over the complete basis."""
    n = len(problem.weights)
    shape = sector.costs.shape
    if shape != (2,) * n or len(sector.instance.bounds) != 1:
        raise ValueError("Bucher QCE encoding must preserve one binary axis per original item and one budget")
    choices_by_item = [qce_item_variables(item, encoding) for item in range(n)]
    items = {take: (item, skip) for item, (take, skip) in enumerate(choices_by_item)}
    loads = np.zeros(shape, dtype=np.int64)
    profits = np.zeros(shape, dtype=np.int64)
    seen = set()
    for axis, choices in enumerate(sector.options):
        names = tuple(None if column is None else sector.instance.names[column] for column in choices)
        take = next((name for name in names if name in items), None)
        if take is None:
            raise ValueError(f"Bucher QCE axis has no original item: {names}")
        item, skip = items[take]
        if set(names) != {take, skip} or item in seen:
            raise ValueError(f"Bucher QCE axis does not encode a unique take/skip choice: {names}")
        seen.add(item)
        selected = (slice(None),) * axis + (names.index(take),)
        loads[selected] += problem.weights[item]
        profits[selected] += problem.values[item]

    feasible = loads <= problem.capacity
    if not np.array_equal(sector.costs, -profits) or not np.array_equal(sector.violations, ~feasible):
        raise ValueError("Bucher QCE encoded values or feasibility differ from the original decisions")
    if profits[feasible].max() != problem.optimal_value:
        raise ValueError("Bucher QCE encoded optimum differs from the original knapsack optimum")


def _penalty(value: int | float, name: str) -> float:
    if type(value) not in (int, float) or value < 0:
        raise ValueError(f"Bucher QCE {name} must be a finite nonnegative number")
    try:
        result = float(value)
    except OverflowError as error:
        raise ValueError(f"Bucher QCE {name} must be a finite nonnegative number") from error
    if not math.isfinite(result):
        raise ValueError(f"Bucher QCE {name} must be a finite nonnegative number")
    return result


def run(problem: Knapsack01, options: dict) -> list[dict]:
    """Optimize IF+XY and report the original knapsack feasibility and optimality."""
    unknown = options.keys() - {"encoding", "depth", "seed", "maxiter", "rho", "eta", "penalty_policy"}
    if unknown:
        raise ValueError(f"Unknown Bucher QCE options: {', '.join(sorted(unknown))}")
    depth, seed, maxiter = options.get("depth", 1), options.get("seed", 2026), options.get("maxiter", 100)
    encoding = options.get("encoding", "mckp")
    if encoding not in QCE_ENCODINGS:
        raise ValueError(f"Unknown QCE encoding {encoding!r}. Choose {', '.join(QCE_ENCODINGS)}")
    penalty_policy = options.get("penalty_policy", "native")
    if penalty_policy not in ("native", "original_profit_bound"):
        raise ValueError("Bucher QCE penalty_policy must be native or original_profit_bound")
    if penalty_policy == "original_profit_bound" and "rho" in options:
        raise ValueError("Bucher QCE rho cannot override the original_profit_bound penalty policy")
    for name, value, minimum in (("depth", depth, 0), ("seed", seed, 0), ("maxiter", maxiter, 1)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"Bucher QCE {name} must be an integer >= {minimum}")
    if (
        sum(map(abs, problem.values)) >= 2**53
        or sum(map(abs, problem.weights)) + abs(problem.capacity) >= 2**53
    ):
        raise ValueError("Bucher QCE knapsack data exceed the exact float64 range")

    with TemporaryDirectory(prefix="knapsack-qce-") as directory:
        path = Path(directory) / "instance.lp"
        path.write_text(to_lp(problem, encoding), encoding="utf-8")
        sector = Sector.from_instance(load_lp(path))
    _verify_original(sector, problem, encoding)
    default_rho = sum(problem.values) + 1 if penalty_policy == "original_profit_bound" else sector.default_rho
    rho = _penalty(options.get("rho", default_rho), "rho")
    eta = _penalty(options.get("eta", rho), "eta")
    diagonal = sector.costs + rho * sector.violations
    evaluation = sector.costs + eta * sector.violations
    if not (math.isfinite(float(diagonal.max() - diagonal.min()))
            and math.isfinite(float(evaluation.max() - evaluation.min()))):
        raise ValueError("Bucher QCE penalties and costs exceed the finite float64 range")
    optimizations = []
    for _, gammas, betas in fit_schedule(
        sector, diagonal, evaluation, depth, maxiter, seed, diagnostics=optimizations
    ):
        pass
    state = sector.evolve(diagonal, gammas, betas)
    probabilities = np.abs(state)**2
    probabilities /= probabilities.sum()
    result = sector.metrics(probabilities, evaluation, eta)
    feasible = sector.violations == 0
    feasible_profits = -sector.costs[feasible]
    feasible_probabilities = probabilities[feasible]
    target = (9 * problem.optimal_value + 9) // 10
    return [{
        "variant": "if_xy",
        "p_retained": 1.0,
        "p_feasible_given_retained": result["p_feasible"],
        "p_opt_given_retained": result["p_opt"],
        "expected_feasible_value_given_retained": float(np.dot(feasible_profits, feasible_probabilities)),
        "p90_given_retained": float(feasible_probabilities[feasible_profits >= target].sum()),
        "parameters": {
            "encoding": encoding, "depth": depth, "seed": seed, "maxiter": maxiter,
            "penalty_policy": "explicit" if "rho" in options else penalty_policy, "rho": rho, "eta": eta,
            "gammas": gammas.tolist(), "betas": betas.tolist(),
        },
        "details": {
            "encoding": "take_or_skip_one_hot_lp" if encoding == "mckp" else "one_bin_assignment_lp",
            "binary_variables": len(sector.instance.names),
            "sector_states": int(sector.costs.size),
            "optimal_states": result["optimal_states"],
            "optimizations": optimizations,
        },
    }]
