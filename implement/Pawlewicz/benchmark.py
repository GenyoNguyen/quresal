"""Compare the bounded-window and capacity-indexed exact MCKP algorithms."""

import argparse
import csv
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter

from baseline import capacity_dp
from pawlewicz import solve


CONFIGURATIONS = (
    ("groups", 128, 6),
    ("groups", 512, 6),
    ("groups", 1024, 6),
    ("width", 128, 16),
    ("width", 128, 32),
    ("width", 128, 64),
)
SEEDS = range(5)


def make_instance(group_count, w_max, seed):
    """Generate four non-dominated choices per group at the specified width."""
    rng = Random(seed)
    groups = []
    minimum_total = 0
    for _ in range(group_count):
        minimum = rng.randint(100, 1000)
        minimum_total += minimum
        inner = sorted(rng.sample(range(1, w_max), 2))
        value = rng.randint(0, 100)
        group = []
        for extra in (0, *inner, w_max):
            value += rng.randint(1, 40)
            group.append((minimum + extra, value))
        groups.append(group)
    effective_capacity = group_count * w_max // 2
    return groups, minimum_total + effective_capacity, effective_capacity


def selection_totals(groups, choices):
    weight, value = 0, 0
    for group, index in zip(groups, choices, strict=True):
        if not 0 <= index < len(group):
            raise ValueError(f"invalid item index {index}")
        item_weight, item_value = group[index]
        weight += item_weight
        value += item_value
    return weight, value


def benchmark_case(family, group_count, w_max, seed):
    groups, capacity, effective_capacity = make_instance(group_count, w_max, seed)
    methods = [("pawlewicz", solve), ("capacity_dp", capacity_dp)]
    if seed % 2:
        methods.reverse()
    results, times_ms = {}, {}
    for name, method in methods:
        start = perf_counter()
        results[name] = method(groups, capacity)
        times_ms[name] = (perf_counter() - start) * 1000

    result = results["pawlewicz"]
    baseline_value, baseline_choices = results["capacity_dp"]
    weight, value = selection_totals(groups, result.choices)
    baseline_weight, baseline_reconstructed_value = selection_totals(groups, baseline_choices)
    if (
        result.w_max != w_max
        or weight != result.weight
        or max(weight, baseline_weight) > capacity
        or value != result.profit
        or value != baseline_reconstructed_value
        or value != baseline_value
    ):
        raise RuntimeError(
            f"solver disagreement for {group_count} groups, width {w_max}, seed {seed}"
        )
    return {
        "family": family,
        "groups": group_count,
        "items": 4 * group_count,
        "w_max": w_max,
        "seed": seed,
        "capacity": capacity,
        "effective_capacity": effective_capacity,
        "optimum": value,
        "retained_changes": result.retained_changes,
        "peak_states": result.peak_states,
        "pawlewicz_ms": times_ms["pawlewicz"],
        "capacity_dp_ms": times_ms["capacity_dp"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write individual seeded runs to CSV")
    args = parser.parse_args()
    rows = []
    print(f"{'Groups':>7} {'Width':>5} {'R':>6} {'Changes':>8} {'States':>7} {'Pawlewicz ms':>13} {'Capacity DP ms':>15} {'Ratio':>8}")
    for family, group_count, w_max in CONFIGURATIONS:
        cases = [benchmark_case(family, group_count, w_max, seed) for seed in SEEDS]
        rows.extend(cases)
        pawlewicz_ms = median(row["pawlewicz_ms"] for row in cases)
        capacity_ms = median(row["capacity_dp_ms"] for row in cases)
        retained = median(row["retained_changes"] for row in cases)
        states = median(row["peak_states"] for row in cases)
        print(
            f"{group_count:>7} {w_max:>5} {cases[0]['effective_capacity']:>6} "
            f"{retained:>8} {states:>7} {pawlewicz_ms:>13.2f} {capacity_ms:>15.2f} "
            f"{capacity_ms / pawlewicz_ms:>7.2f}x"
        )
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
