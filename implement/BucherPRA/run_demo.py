"""Run a paired exact/approximate IF-QAOA study with the author's C backend."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


WORKSPACE = Path(__file__).resolve().parent
UPSTREAM = WORKSPACE / ".deps" / "fast-qaoa-c"
if not (UPSTREAM / "fastqaoa").is_dir():
    raise SystemExit("Run implement/BucherPRA/setup.sh from the project root to build FastQAOA v0.2.0.")
sys.path.insert(0, str(UPSTREAM))

from fastqaoa import optimize_qaoa_lbfgs, params, qaoa
from fastqaoa.ctypes.qpe_qaoa import qpe_qaoa_norm
from fastqaoa.indicator import get_indicator_interpolator, interpolate_diagonals
from problems.integer_knapsack import IntegerKnapsack
from problems.knapsack import Knapsack


DEPTHS = (1, 3, 6)
ANCILLA_COUNTS = (2, 4, 6, 8)


def evaluate(instance, interpolators, *, depths=DEPTHS, maxiter=100, include_details=False, last_only=False):
    raw_cost, residual = instance.diagonalized()
    masked_cost = instance.masked_cost()
    feasible = residual.to_numpy() >= 0
    values = -raw_cost.to_numpy()
    feasible_values = values[feasible]
    optimum = feasible_values.max()
    optimal = feasible & (values == optimum)
    random_value = feasible_values.sum() / len(values)
    if include_details:
        if all(float(value).is_integer() for value in instance.costs):
            threshold = (9 * int(optimum) + 9) // 10
        else:
            threshold = 0.9 * float(optimum)
        near_optimal = feasible & (values >= threshold)

    # Follow experiment_runner_eval: the same scale and trained angles apply to
    # the exact phase and to the ungated objective inside the approximate QPE.
    scale = instance.n_qubits / (optimum or 1)
    masked_hamiltonian = masked_cost * scale
    raw_hamiltonian = raw_cost * scale
    scaled_residual = residual
    if interpolators and (residual.min_val != 0 or residual.max_val != 0):
        scaled_residual = residual.scale_between_sym()
    indicators = {
        count: interpolate_diagonals(interpolator, scaled_residual)
        for count, interpolator in interpolators.items()
    }

    betas, gammas = np.full(1, 0.1), np.full(1, 0.1)
    optimizations = []
    for depth in depths:
        if depth:
            betas, gammas = params.interpolate(depth, betas, gammas)
            result = optimize_qaoa_lbfgs(masked_hamiltonian, masked_cost, betas, gammas, maxiter=maxiter)
            betas, gammas = result.betas, result.gammas
            if include_details:
                optimizations.append({
                    "depth": depth,
                    "status": result.status.name,
                    "iterations": result.it,
                    "objective_evaluations": result.calls,
                })
            layer_betas, layer_gammas = betas, gammas
        else:
            layer_betas, layer_gammas = np.empty(0), np.empty(0)
        if last_only and depth != depths[-1]:
            continue

        exact = qaoa(masked_hamiltonian, layer_betas, layer_gammas).to_numpy()
        states = [(0, exact, 1.0, np.empty(0))]
        for count, indicator in indicators.items():
            state, p_post, layer_retention = qpe_qaoa_norm(
                raw_hamiltonian, indicator, layer_betas, layer_gammas
            )
            # The C backend can normalize a zero-norm branch and propagate NaNs
            # at later layers. Such an attempt has zero chance of being retained.
            if np.any(layer_retention == 0):
                p_post = 0.0
            states.append((count, state.to_numpy(), p_post, layer_retention))

        for count, state, p_post, layer_retention in states:
            p_opt = p_feasible = raar = None
            expected_value = p90 = None
            if p_post != 0:
                probabilities = np.abs(state) ** 2
                p_opt = float(probabilities[optimal].sum())
                p_feasible = float(probabilities[feasible].sum())
                if include_details or optimum != random_value:
                    expected_value = probabilities[feasible] @ feasible_values
                if optimum != random_value:
                    raar = float((expected_value - random_value) / (optimum - random_value))
                if include_details:
                    p90 = float(probabilities[near_optimal].sum())
            row = {
                "dataset": type(instance).__name__ if instance.id >= 0 else "Toy",
                "n_items": instance.n_qubits,
                "instance_id": instance.id,
                "depth": depth,
                "method": "approximate" if count else "exact",
                "qpe_ancillae": count if count else "",
                "optimal_value": optimum,
                "p_post": p_post,
                "p_feasible_given_post": p_feasible,
                "p_opt_given_post": p_opt,
                "p_opt_per_attempt": 0.0 if p_opt is None else p_post * p_opt,
                "raar_given_post": raar,
            }
            if include_details:
                row["expected_feasible_value_given_post"] = (
                    float(expected_value) if expected_value is not None else None
                )
                row["p90_given_post"] = p90
                row["details"] = {
                    "betas": layer_betas.tolist(),
                    "gammas": layer_gammas.tolist(),
                    "phase_scale": float(scale),
                    "optimizations": optimizations.copy(),
                    "p_retained_by_layer": [
                        float(p) if np.isfinite(p) else None for p in layer_retention
                    ],
                }
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=WORKSPACE / "results.csv")
    parser.add_argument("--seed", type=int, default=2025, help="seed for selecting instances")
    parser.add_argument("--instances-per-size", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.instances_per_size <= 256 or args.seed < 0:
        parser.error("select 1–256 instances per size and use a nonnegative seed")

    rng = np.random.default_rng(args.seed)
    dataset = IntegerKnapsack.get_instances()
    selected = [Knapsack(id=-1, n_qubits=3, max_capacity=5, weights=[2, 3, 4], costs=[3, 4, 8])]
    for size in (6, 10):
        instances = sorted(dataset[size], key=lambda instance: instance.id)
        indices = sorted(rng.choice(len(instances), size=args.instances_per_size, replace=False))
        selected.extend(instances[i] for i in indices)

    interpolators = {
        count: get_indicator_interpolator(count, subdiv=4, shift=0.6)
        for count in ANCILLA_COUNTS
    }
    rows = [row for instance in selected for row in evaluate(instance, interpolators)]
    with args.output.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(selected)} instances, {len(rows)} configurations: {args.output}")


if __name__ == "__main__":
    main()
