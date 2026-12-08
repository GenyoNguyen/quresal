"""Statevector copula-QAOA for small 0–1 knapsack instances, arXiv:2603.00260v1."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Knapsack:
    weights: tuple[int, ...]
    values: tuple[int, ...]
    capacity: int
    steepness: float = 8.0

    def __post_init__(self) -> None:
        if len(self.weights) != len(self.values) or not 2 <= len(self.weights) <= 16:
            raise ValueError("provide equally sized weights and values for 2–16 items")
        if any(type(x) is not int or x <= 0 for x in (*self.weights, *self.values, self.capacity)):
            raise ValueError("weights, values and capacity must be positive integers")
        if self.capacity >= sum(self.weights):
            raise ValueError("capacity must be smaller than the sum of weights for the logistic warm start")
        if max(sum(self.weights), sum(self.values)) > np.iinfo(np.int64).max:
            raise ValueError("total weight and value must fit in int64")
        if type(self.steepness) not in (float, int) or not math.isfinite(self.steepness) or self.steepness < 0:
            raise ValueError("steepness must be a finite nonnegative number")

    def warm_start(self) -> tuple[list[int], list[int], Fraction, np.ndarray]:
        ratios = [Fraction(v, w) for w, v in zip(self.weights, self.values)]
        order = sorted(range(len(ratios)), key=ratios.__getitem__, reverse=True)
        picked = []
        load = 0
        for item in order:
            if load + self.weights[item] > self.capacity:
                break
            picked.append(item)
            load += self.weights[item]
        stop = ratios[item]
        log_c = math.log((sum(self.weights) - self.capacity) / self.capacity)
        differences = np.array([float(ratio - stop) for ratio in ratios])
        with np.errstate(over="ignore"):
            logits = float(self.steepness) * differences - log_c
            probabilities = np.exp(-np.logaddexp(0.0, -logits))
        return order, picked, stop, probabilities


def ring_edges(order: list[int]) -> list[tuple[int, int]]:
    """Apply even-start pairs, odd-start pairs, then the directed wrap edge."""
    even = list(zip(order[::2], order[1::2]))
    odd = list(zip(order[1::2], order[2::2]))
    return even + odd + ([(order[-1], order[0])] if len(order) > 2 else [])


def copula_rotation(pi: float, pj: float, theta: float) -> np.ndarray:
    """R in the basis indexed by i + 2*j; its first column encodes the joint law."""
    q0 = pj * (1 - theta * pi * (1 - pj))
    q1 = pj * (1 + theta * (1 - pi) * (1 - pj))
    c, s = math.sqrt(1 - pi), math.sqrt(pi)
    c0, s0 = math.sqrt(1 - q0), math.sqrt(q0)
    c1, s1 = math.sqrt(1 - q1), math.sqrt(q1)
    return np.array([
        [c0 * c, -c0 * s, -s0 * c, s0 * s],
        [c1 * s, c1 * c, -s1 * s, -s1 * c],
        [s0 * c, -s0 * s, c0 * c, -c0 * s],
        [s1 * s, s1 * c, c1 * s, c1 * c],
    ])


def pair_gate(rotation: np.ndarray, beta: float) -> np.ndarray:
    pair_phases = np.exp(-1j * beta * np.array([2, 0, 0, -2]))
    return (rotation * pair_phases) @ rotation.T


def pair_indices(n: int, i: int, j: int) -> np.ndarray:
    indices = np.arange(1 << n, dtype=np.int64)
    mask = (1 << i) | (1 << j)
    base = indices[(indices & mask) == 0]
    return base | np.array([0, 1 << i, 1 << j, mask])[:, None]


def basis_data(problem: Knapsack, marginals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(1 << len(problem.weights), dtype=np.int64)
    loads, values = np.zeros_like(indices), np.zeros_like(indices)
    state = np.ones(indices.size, dtype=np.complex128)
    for i, (w, v, marginal) in enumerate(zip(problem.weights, problem.values, marginals)):
        selected = (indices >> i) & 1
        loads += w * selected
        values += v * selected
        state *= np.sqrt(np.where(selected, marginal, 1 - marginal))
    return loads, values, state


def state_metrics(state: np.ndarray, values: np.ndarray, feasible: np.ndarray, optimum: int) -> dict:
    probabilities = np.abs(state) ** 2
    probabilities /= probabilities.sum()
    pf = float(probabilities[feasible].sum())
    score = float(probabilities[feasible] @ values[feasible])
    return {
        "feasible_probability": pf,
        "optimal_probability": float(probabilities[feasible & (values == optimum)].sum()),
        "near_optimal_probability": float(probabilities[feasible & (values >= (9 * optimum + 9) // 10)].sum()),
        "feasible_reward": score,
        "conditional_ratio": score / pf / optimum if pf > 0 and optimum > 0 else None,
    }


def optimize_layer(state, phase_values, reward, groups, gates, betas, gammas, capture_landscape):
    """Optimize the newly appended pair of angles with the previous state fixed."""
    best_score = -math.inf
    best_state = state
    best_angle = (0.0, 0.0)
    landscape = []
    grid = len(gammas)
    residues = phase_values % grid  # exact discrete phases even for large integer values
    for g, gamma in enumerate(gammas):
        # H_C = sum_i v_i Z_i differs from -2 V(x) by a global phase.
        after_cost = state * np.exp((2j * np.pi / grid) * ((g * residues) % grid))
        for beta, pair_gates in zip(betas, gates):
            candidate = after_cost.copy()
            for indices, gate in zip(groups, pair_gates):
                candidate[indices] = np.einsum("ab,bc->ac", gate, candidate[indices])
            score = float(np.sum(np.abs(candidate) ** 2 * reward))
            if score > best_score:
                best_score, best_state, best_angle = score, candidate, (float(beta), float(gamma))
            if capture_landscape:
                landscape.append((float(beta), float(gamma), score))
    return best_state, best_angle, landscape


def run(problem: Knapsack, depth: int, grid: int, capture_landscape: bool = False) -> tuple[dict, list]:
    order, picked, stop, marginals = problem.warm_start()
    loads, values, initial = basis_data(problem, marginals)
    feasible = loads <= problem.capacity
    optimum = int(values[feasible].max())
    edges = ring_edges(order)

    def bitstring(basis: int) -> str:
        return "".join(str((int(basis) >> i) & 1) for i in range(len(order)))

    optimum_indices = np.flatnonzero(feasible & (values == optimum))
    lazy_index = sum(1 << item for item in picked)
    value_gcd = math.gcd(*problem.values)
    phase_values = values // value_gcd
    reward = np.where(feasible, phase_values, 0)
    result = {
        "instance": {"weights": problem.weights, "values": problem.values, "capacity": problem.capacity,
                     "steepness": problem.steepness},
        "grid_size_per_angle": grid,
        "depth_requested": depth,
        "exact_optimum": {"value": optimum, "weight": int(loads[optimum_indices[0]]),
                          "bits": bitstring(optimum_indices[0]), "num_optima": len(optimum_indices)},
        "lazy_greedy": {"value": int(values[lazy_index]), "weight": int(loads[lazy_index]),
                        "bits": bitstring(lazy_index)},
        "stopping_ratio": str(stop),
        "warm_start_marginals": marginals.tolist(),
        "ring_edges_zero_based": edges,
        "warm_start": state_metrics(initial, values, feasible, optimum),
        "mixers": [],
    }
    betas = np.arange(grid) * (np.pi / grid)
    # Sweep one phase period, up to a global phase. Rescaling all values by an
    # integer then rescales gamma inversely instead of duplicating samples.
    gammas = betas / value_gcd
    groups = [pair_indices(len(order), i, j) for i, j in edges]
    all_landscapes = []
    for theta in (-1, 0):
        if depth == 0:
            break
        rotations = [copula_rotation(marginals[i], marginals[j], theta) for i, j in edges]
        gates = [[pair_gate(rotation, beta) for rotation in rotations] for beta in betas]
        state = initial
        layers = []
        for layer in range(1, depth + 1):
            state, (beta, gamma), landscape = optimize_layer(
                state, phase_values, reward, groups, gates, betas, gammas, capture_landscape and layer == 1,
            )
            layers.append({"depth": layer, "beta": beta, "gamma": gamma,
                           **state_metrics(state, values, feasible, optimum)})
            all_landscapes.extend((theta, beta, gamma, score * value_gcd) for beta, gamma, score in landscape)
        result["mixers"].append({"theta": theta, "layers": layers})
    return result, all_landscapes


def print_result(result: dict) -> None:
    best, lazy = result["exact_optimum"], result["lazy_greedy"]
    print(f"Exact optimum {best['value']} (bits {best['bits']}, weight {best['weight']})")
    print(f"Lazy greedy {lazy['value']} (bits {lazy['bits']}, weight {lazy['weight']})")
    print(f"{'Method':<18} {'p':>2} {'P_F (%)':>10} {'P_* (%)':>10} {'Ar (%)':>10} {'E[V*1_F]':>11}")
    rows = [("Product warm start", 0, result["warm_start"])]
    for mixer in result["mixers"]:
        rows.extend((f"Ring theta={mixer['theta']}", layer["depth"], layer) for layer in mixer["layers"])
    for label, depth, metrics in rows:
        ratio = metrics["conditional_ratio"]
        ar = f"{100 * ratio:.4f}" if ratio is not None else "—"
        print(f"{label:<18} {depth:>2} {100 * metrics['feasible_probability']:>10.4f} "
              f"{100 * metrics['optimal_probability']:>10.4f} {ar:>10} {metrics['feasible_reward']:>11.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, default=Path(__file__).with_name("example.json"))
    parser.add_argument("--depth", type=int, default=1, help="number of layers (0–5)")
    parser.add_argument("--grid", type=int, default=41, help="points per angle per period (2–129)")
    parser.add_argument("--output", type=Path, help="save angles and metrics to JSON")
    parser.add_argument("--landscape", type=Path, help="save first-layer objective grid to CSV")
    args = parser.parse_args()
    if not 0 <= args.depth <= 5 or not 2 <= args.grid <= 129:
        parser.error("depth must be in 0–5 and grid size in 2–129")
    if args.landscape and args.depth == 0:
        parser.error("--landscape requires at least one layer")
    try:
        data = json.loads(args.instance.read_text(encoding="utf-8"))
        problem = Knapsack(tuple(data["weights"]), tuple(data["values"]), data["capacity"],
                           data.get("steepness", 8.0))
    except (KeyError, OSError, OverflowError, TypeError, ValueError) as error:
        parser.error(str(error))
    result, landscape = run(problem, args.depth, args.grid, args.landscape is not None)
    print_result(result)
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.landscape is not None:
        with args.landscape.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(("theta", "beta", "gamma", "score"))
            writer.writerows(landscape)


if __name__ == "__main__":
    main()
