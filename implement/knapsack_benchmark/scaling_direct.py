"""Evaluate p=1 IF+XY and fixed-target slackless LR-QAOA on common SKP inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from fastqaoa.ctypes.diagonals import Diagonals
from fastqaoa.ctypes.lib import NP_REAL
from fastqaoa.ctypes.qaoa import grad_qaoa, qaoa
from scipy.optimize import minimize

from ..Heuvel.van_den_heuvel_demo import Knapsack, formulations
from .contract import Knapsack01, normalize_row, read_instance


FIT_SEED = 2026
SAMPLING_SEED = 2026
ATTEMPTS = 1024
MAX_ITER = 100


def subset_totals(coefficients: tuple[int, ...]) -> np.ndarray:
    totals = np.zeros(1 << len(coefficients), dtype=np.int64)
    for bit, coefficient in enumerate(coefficients):
        stride = 1 << bit
        totals[stride : 2 * stride] = totals[:stride] + coefficient
    return totals


def probability_vector(diagonal: Diagonals, gamma: float, beta: float) -> np.ndarray:
    # FastQAOA uses a positive phase angle and the conventional negative mixer.
    state = qaoa(diagonal, [beta], [-gamma]).to_numpy()
    probabilities = np.square(state.real) + np.square(state.imag)
    total = float(probabilities.sum())
    if abs(total - 1) > 1e-9:
        raise RuntimeError(f"Invalid unitary state norm: {total}")
    return probabilities / total


def fit_if(problem: Knapsack01, weights: np.ndarray, values: np.ndarray):
    # Eq. (19) with the empty choice as incumbent, and the relaxed optimum
    # that picks every item. Use the same positive margin as the dense demo.
    lower_bound = sum(problem.values)
    rho = lower_bound + 1e-9 * max(1.0, lower_bound)
    energies = -values + rho * (weights > problem.capacity)
    scale = float(np.ptp(energies)) or 1.0
    normalized = Diagonals.from_numpy((energies - energies.min()) / scale)

    def objective(parameters):
        gamma, beta = parameters
        value, beta_grad, gamma_grad = grad_qaoa(normalized, normalized, [beta], [-gamma])
        return value, np.array([-gamma_grad[0], beta_grad[0]])

    initial = np.random.default_rng(FIT_SEED).uniform(0.25, 0.75, size=2)
    result = minimize(
        objective, initial, method="BFGS", jac=True, options={"maxiter": MAX_ITER, "gtol": 1e-7},
    )
    return normalized, result, scale, rho


def greedy_load(problem: Knapsack01) -> int:
    order = sorted(
        range(len(problem.weights)),
        key=lambda i: Fraction(problem.values[i], problem.weights[i]),
        reverse=True,
    )
    load = 0
    for i in order:
        if load + problem.weights[i] <= problem.capacity:
            load += problem.weights[i]
    return load


def fixed_lr(problem: Knapsack01, weights: np.ndarray, values: np.ndarray):
    full_width = len(problem.weights) + problem.capacity.bit_length()
    native = Knapsack(problem.weights, problem.values, problem.capacity, full_slack_limit=full_width)
    target = greedy_load(problem)
    # A maximal feasible packing has unused capacity below the maximum weight.
    case = next(case for case in formulations(native) if case.name == "slackless" and case.target == target)
    fields, couplers, _ = case.build_qubo(native).to_ising()
    scale = max(abs(coefficient) for coefficient in (*fields, *couplers.values())) or 1.0
    energies = float(case.penalty) * np.square(weights - target) - values
    return (energies - energies.min()) / scale, case, scale


def score(
    problem: Knapsack01, weights: np.ndarray, values: np.ndarray, probabilities: np.ndarray,
) -> tuple[dict, dict]:
    feasible = weights <= problem.capacity
    optimal = feasible & (values == problem.optimal_value)
    near_optimal = feasible & (values >= (9 * problem.optimal_value + 9) // 10)
    outcomes = {
        "p_retained": 1.0,
        "p_feasible_given_retained": float(probabilities[feasible].sum()),
        "p_opt_given_retained": float(probabilities[optimal].sum()),
        "p90_given_retained": float(probabilities[near_optimal].sum()),
        "expected_feasible_value_given_retained": float(probabilities[feasible] @ values[feasible]),
    }
    draws = np.random.default_rng(SAMPLING_SEED).choice(probabilities.size, size=ATTEMPTS, p=probabilities)
    feasible_draws = draws[feasible[draws]]
    best = feasible_draws[values[feasible_draws].argmax()] if feasible_draws.size else None
    sample = {
        "attempts": ATTEMPTS,
        "sampling_seed": SAMPLING_SEED,
        "sample_feasible": int(feasible_draws.size),
        "sample_optimal": int(optimal[draws].sum()),
        "sample_best_value": int(values[best]) if best is not None else None,
        "sample_best_weight": int(weights[best]) if best is not None else None,
        "sample_best_mask": int(best) if best is not None else None,
    }
    return outcomes, sample


def evaluate(data: dict, path: Path) -> list[dict]:
    instance_id, problem = read_instance({k: data[k] for k in ("id", "weights", "values", "capacity")}, path)
    n = len(problem.weights)
    if not 3 <= n <= 22:
        raise ValueError("This benchmark supports 3 through 22 items")
    started = perf_counter()
    weights, values = subset_totals(problem.weights), subset_totals(problem.values)
    if int(values[weights <= problem.capacity].max()) != problem.optimal_value:
        raise RuntimeError(f"Independent optimum disagrees with subset scoring for {instance_id}")
    preparation_s = perf_counter() - started

    started = perf_counter()
    diagonal, result, scale, rho = fit_if(problem, weights, values)
    gamma, beta = map(float, result.x)
    probabilities = probability_vector(diagonal, gamma, beta)
    del diagonal
    if_s = perf_counter() - started
    outcomes, if_sample = score(problem, weights, values, probabilities)
    del probabilities
    if_row = {
        "variant": "if_xy",
        **outcomes,
        "parameters": {
            "depth": 1, "encoding": "mkp_single_bin", "seed": FIT_SEED, "maxiter": MAX_ITER,
            "rho": rho, "eta": rho, "gamma_normalized": gamma, "gamma": gamma / scale, "beta": beta,
        },
        "details": {
            "sector_states": 1 << n, "binary_variables": n,
            "optimizations": [{
                "depth": 1, "objective_evaluations": int(result.nfev),
                "gradient_evaluations": int(result.njev), "iterations": int(result.nit),
                "status": int(result.status), "success": bool(result.success), "message": str(result.message),
            }],
            **if_sample,
        },
    }

    started = perf_counter()
    energies, formulation, scale = fixed_lr(problem, weights, values)
    diagonal = Diagonals.from_numpy(energies)
    del energies
    probabilities = probability_vector(diagonal, 1.0, 1.0)
    del diagonal
    lr_s = perf_counter() - started
    outcomes, lr_sample = score(problem, weights, values, probabilities)
    lr_row = {
        "variant": "slackless_fixed_greedy",
        **outcomes,
        "parameters": {
            "depth": 1, "target_policy": "descending_value_weight_skip_overweight",
            "slackless_target": formulation.target, "penalty": float(formulation.penalty),
            "ising_scale": scale, "gamma_normalized": 1.0, "beta": 1.0,
        },
        "details": {"sector_states": 1 << n, "binary_variables": n, "slack_variables": 0, **lr_sample},
    }
    rows = []
    for method, row, seconds in (("bucher_qce", if_row, if_s), ("heuvel", lr_row, lr_s)):
        normalized = normalize_row(row, instance_id, problem, {"id": method, "method": method})
        rows.append({
            **normalized, "items": n, "family": data["family"], "instance_seed": data["seed"],
            "capacity": problem.capacity, "shared_preparation_seconds": preparation_s,
            "solve_seconds": seconds,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    if NP_REAL is not np.float64:
        raise RuntimeError("Use the FastQAOA double-precision kernel (QAOA_FLOAT=64)")
    raw = args.instances.read_bytes()
    cases = json.loads(raw)
    rows = []
    for case in cases:
        current = evaluate(case, args.instances)
        rows.extend(current)
        print(
            f"{case['id']} "
            + " ".join(f"{row['method']} {row['solve_seconds']:.2f}s" for row in current),
            flush=True,
        )
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    with args.output_prefix.with_suffix(".json").open("w", encoding="utf-8") as output:
        json.dump({
            "input_sha256": hashlib.sha256(raw).hexdigest(),
            "precision": "float64",
            "backend": "FastQAOA C statevector, exact probabilities on the original SKP",
            "results": rows,
        }, output, indent=2, allow_nan=False)
        output.write("\n")
    with args.output_prefix.with_suffix(".csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({
            **row, "parameters": json.dumps(row["parameters"]), "details": json.dumps(row["details"]),
        } for row in rows)


if __name__ == "__main__":
    main()
