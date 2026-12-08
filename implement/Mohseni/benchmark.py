"""Paired copula ablation on 30 small inverse-strongly-correlated instances."""

import argparse
import csv
import random
from pathlib import Path
from statistics import median

from copula_qaoa import Knapsack, run


def generate_instance(seed: int) -> Knapsack:
    rng = random.Random(seed)
    values = tuple(rng.randint(1, 1000) for _ in range(8))
    weights = tuple(value + rng.randint(98, 102) for value in values)
    percent = rng.randint(10, 20)
    capacity = (percent * sum(weights) + 99) // 100
    return Knapsack(weights, values, capacity)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--output", type=Path, help="path to the per-seed CSV")
    args = parser.parse_args()
    output_path = args.output or Path("benchmark.csv" if args.depth == 1 else f"benchmark-p{args.depth}.csv")
    rows = []
    comparisons = {metric: [] for metric in ("feasible_probability", "optimal_probability", "conditional_ratio",
                                              "normalized_feasible_reward")}

    for seed in range(30):
        problem = generate_instance(seed)
        result, _ = run(problem, depth=args.depth, grid=41)
        optimum = result["exact_optimum"]["value"]
        methods = [("warm_start", 0, result["warm_start"])]
        methods.extend(
            (f"theta={mixer['theta']}", layer["depth"], layer)
            for mixer in result["mixers"]
            for layer in mixer["layers"]
        )
        seed_rows = []
        for name, depth, metrics in methods:
            seed_rows.append({
                "seed": seed, "weights": " ".join(map(str, problem.weights)),
                "values": " ".join(map(str, problem.values)), "capacity": problem.capacity,
                "exact_optimum": optimum, "method": name, "depth": depth,
                "feasible_probability": metrics["feasible_probability"],
                "optimal_probability": metrics["optimal_probability"],
                "conditional_ratio": metrics["conditional_ratio"],
                "normalized_feasible_reward": metrics["feasible_reward"] / optimum if optimum else None,
            })
        copula, independent = (row for row in seed_rows if row["depth"] == args.depth)
        for metric, differences in comparisons.items():
            if copula[metric] is not None and independent[metric] is not None:
                differences.append(copula[metric] - independent[metric])
        rows.extend(seed_rows)

    fields = list(rows[0])
    if args.depth == 1:
        fields.remove("depth")
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"Paired differences (theta=-1 minus theta=0), p={args.depth}, 41x41 grid")
    for metric, differences in comparisons.items():
        wins = sum(delta > 1e-12 for delta in differences)
        print(f"{metric:<27} median {100 * median(differences):>+7.3f} pp | higher in {wins}/{len(differences)}")


if __name__ == "__main__":
    main()
