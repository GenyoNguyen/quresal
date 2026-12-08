"""Replay the released QTG p=1 experiment exactly in profit sectors."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from math import tau
from pathlib import Path
from subprocess import CalledProcessError

import numpy as np
from numpy.typing import NDArray

from demo.crosscheck import read_instance
from demo.qtg import Knapsack, evolve, make_qtg

from .nlopt_exact import bobyqa
from .replay import COMMIT, read_results, run


@dataclass(frozen=True)
class ProfitSectors:
    profits: NDArray[np.int64]
    initial: NDArray[np.float64]
    optimum: int
    greedy: int
    feasible: int
    reorders_ratio_ties: bool


def c_ratio_order(problem: Knapsack) -> list[int]:
    """Match the released C's descending, last-pivot partition and tie order."""
    ratios = [v / w for v, w in zip(problem.values, problem.weights)]
    order = list(range(len(ratios)))

    def quicksort(first: int, last: int) -> None:
        if first >= last:
            return
        pivot = ratios[order[last]]
        split = first
        for cursor in range(first, last):
            if ratios[order[cursor]] >= pivot:
                order[cursor], order[split] = order[split], order[cursor]
                split += 1
        order[split], order[last] = order[last], order[split]
        quicksort(first, split - 1)
        quicksort(split + 1, last)

    quicksort(0, len(order) - 1)
    return order


def profit_sectors(problem: Knapsack, bias: int) -> ProfitSectors:
    """Aggregate all QTG leaves by profit without enumerating bit strings."""
    order = c_ratio_order(problem)
    reorders_ties = order != sorted(order, key=lambda i: (-(problem.values[i] / problem.weights[i]), i))
    capacity = min(problem.capacity, sum(problem.weights))
    max_cells = 8_000_000
    if capacity + 1 > max_cells:
        raise ValueError("profit-sector preparation would exceed 8 million load–profit cells")
    best = np.zeros(capacity + 1, dtype=np.int64)
    counts = np.zeros(capacity + 1, dtype=np.uint64)
    counts[0] = 1
    greedy, remaining = 0, capacity
    take_bits = []
    for index in order:
        weight, value = problem.weights[index], problem.values[index]
        chosen = weight <= remaining
        take_bits.append(chosen)
        if chosen:
            greedy += value
            remaining -= weight
        if weight <= capacity:
            best[weight:] = np.maximum(best[weight:], best[:-weight] + value)
            counts[weight:] += counts[:-weight]

    optimum = int(best[-1])
    if (capacity + 1) * (optimum + 1) > max_cells:
        raise ValueError("profit-sector preparation would exceed 8 million load–profit cells")
    probability = np.zeros((capacity + 1, optimum + 1), dtype=np.float64)
    take_mass = np.empty_like(probability)
    probability[0, 0] = 1.0
    for index, chosen in zip(order, take_bits):
        weight, value = problem.weights[index], problem.values[index]
        if weight > capacity:
            continue
        p_take = (1 + bias * chosen) / (bias + 2)
        p_skip = (1 + bias * (not chosen)) / (bias + 2)
        fits = slice(capacity - weight + 1)
        low_profits = slice(optimum - value + 1)
        source = take_mass[fits, low_profits]
        np.multiply(probability[fits, low_profits], p_take, out=source)
        probability[fits, :] *= p_skip
        probability[weight:, value:] += source

    mass = probability.sum(axis=0)
    if not np.isclose(mass.sum(), 1.0, rtol=0, atol=2e-13):
        raise RuntimeError("QTG branch probabilities did not sum to one")
    profits = np.flatnonzero(mass)
    return ProfitSectors(profits, np.sqrt(mass[profits]), optimum, greedy, sum(map(int, counts)), reorders_ties)


def probabilities(problem: ProfitSectors, gamma: float, beta: float) -> NDArray[np.float64]:
    initial = problem.initial
    after_phase = initial * np.exp(-1j * gamma * problem.profits)
    overlap = np.sum(initial * after_phase)
    after_mixer = after_phase + (np.exp(-1j * beta) - 1.0) * overlap * initial
    return np.abs(after_mixer)**2


def optimize(problem: ProfitSectors, grid: int, library: Path) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Scan the released C's grid order, then call the same NLopt BOBYQA."""
    best_value = float("-inf")
    best_pair = (0.0, 0.0)

    def expected(angles) -> float:
        return float(np.sum(problem.profits * probabilities(problem, *angles)))

    step = tau / grid
    for gamma_index in range(grid):
        for beta_index in range(grid):
            pair = (gamma_index * step, beta_index * step)
            value = expected(pair)
            if value > best_value:
                best_value, best_pair = value, pair

    fitted, status, evaluations = bobyqa(library, lambda angles: -expected(angles), best_pair)
    return np.asarray(best_pair), fitted, status, evaluations


def check_dense(problem: Knapsack, compressed: ProfitSectors, bias: int, angles: np.ndarray) -> None:
    """Compare every profit outcome with an explicit bit-string simulation."""
    order = c_ratio_order(problem)
    reordered = Knapsack(tuple(problem.weights[i] for i in order), tuple(problem.values[i] for i in order),
                         problem.capacity)
    dense = make_qtg(reordered, bias)
    if (len(dense.masks), dense.optimum, dense.greedy_value) != (
        compressed.feasible, compressed.optimum, compressed.greedy,
    ):
        raise RuntimeError("compressed support differs from explicit state enumeration")
    direct = np.abs(evolve(dense, [angles]))**2
    distribution = np.bincount(dense.values, weights=direct, minlength=compressed.optimum + 1)
    observed = np.zeros_like(distribution)
    observed[compressed.profits] = probabilities(compressed, *angles)
    np.testing.assert_allclose(observed, distribution, atol=1e-14, rtol=0)


def replay_case(source: Path, library: Path, config: Path, fields: list[str]) -> dict:
    instance, _, _, configured_optimizer, grid, bias, *_ = fields
    grid, bias = int(grid), int(bias)
    problem = read_instance(instance, source)
    size = len(problem.weights)
    if size != int(instance.split("_", 2)[1]):
        raise ValueError(f"instance name and input size differ for {instance}")
    compressed = profit_sectors(problem, bias)
    start, angles, status, evaluations = optimize(compressed, grid, library)
    if size <= 12:
        check_dense(problem, compressed, bias, angles)
    prob = probabilities(compressed, *angles)
    ratio = float(np.sum(prob * compressed.profits) / compressed.optimum)
    p_beat = float(prob[compressed.profits > compressed.greedy].sum())
    p_optimal = float(prob[compressed.profits == compressed.optimum].sum())
    old_states, old_optimum, old_greedy, old_ratio, old_p_beat = read_results(
        source / "instances" / instance / "qtg/p_1/powell/results.txt",
    )
    greedy_ratio = compressed.greedy / compressed.optimum
    if (compressed.feasible, compressed.optimum) != (old_states, old_optimum) or abs(greedy_ratio - old_greedy) > 5.01e-7:
        raise RuntimeError(f"size {size}: feasible count, optimum or greedy value differs from archive")

    return {
        "items": size, "instance": instance, "configuration": config.name,
        "bias": bias, "grid_per_angle": grid,
        "configured_optimizer": configured_optimizer, "replay_optimizer": "NLopt BOBYQA",
        "optimizer_inferred_from_archive": configured_optimizer != "powell",
        "c_reorders_ratio_ties": compressed.reorders_ratio_ties,
        "feasible_states": compressed.feasible, "profit_sectors": len(compressed.profits),
        "optimum": compressed.optimum, "very_greedy_value": compressed.greedy,
        "very_greedy_ratio": f"{greedy_ratio:.10f}",
        "gamma_initial": f"{start[0]:.16g}", "beta_initial": f"{start[1]:.16g}",
        "gamma": f"{angles[0]:.16g}", "beta": f"{angles[1]:.16g}",
        "nlopt_status": status, "nlopt_evaluations": evaluations,
        "p_feasible": f"{prob.sum():.10f}", "p_optimal": f"{p_optimal:.10f}",
        "expected_ratio": f"{ratio:.10f}", "archived_expected_ratio": f"{old_ratio:.6f}",
        "abs_ratio_difference": f"{abs(ratio - old_ratio):.10g}",
        "p_beat_very_greedy": f"{p_beat:.10f}", "archived_p_beat_very_greedy": f"{old_p_beat:.6f}",
        "abs_p_beat_difference": f"{abs(p_beat - old_p_beat):.10g}",
    }


def replay(source: Path, library: Path, sizes: list[int]) -> list[dict]:
    if run(["git", "rev-parse", "HEAD"], source).strip() != COMMIT:
        raise ValueError("the 0–1 source checkout must use the pinned commit")
    settings = {}
    for config in (source / "benchmark_instances").glob("benchmark_instance_n*_g*.txt"):
        for line in config.read_text().splitlines():
            fields = line.split()
            if line.startswith("n_") and fields[1:3] == ["qtg", "1"]:
                size = int(fields[0].split("_", 2)[1])
                if size in settings:
                    raise ValueError(f"multiple depth-one QTG configurations for size {size}")
                settings[size] = (config, fields)
    if missing := sorted(set(sizes) - settings.keys()):
        raise ValueError(f"missing depth-one QTG configurations for sizes {missing}")
    return [replay_case(source, library, *settings[size]) for size in sorted(set(sizes))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", choices=range(5, 36), default=list(range(5, 36)))
    parser.add_argument("--source", type=Path, required=True, help="existing checkout at the pinned commit")
    parser.add_argument("--nlopt", type=Path, required=True, help="shared library built from the pinned NLopt submodule")
    parser.add_argument("--csv", type=Path, help="write the results to a CSV instead of stdout")
    args = parser.parse_args()
    try:
        rows = replay(args.source.resolve(), args.nlopt.resolve(), args.sizes)
        output = args.csv.open("w", newline="", encoding="utf-8") if args.csv else sys.stdout
        try:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        finally:
            if args.csv:
                output.close()
    except (OSError, RuntimeError, ValueError, CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
