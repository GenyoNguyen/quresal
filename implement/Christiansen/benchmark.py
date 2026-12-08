"""Paired benchmark of biased QTG and uniform feasible state preparation."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from demo.qtg import Knapsack, make_qtg, optimize


def instance(family: str, size: int, seed: int) -> Knapsack:
    rng = random.Random(f"{family}:{size}:{seed}")
    weights = tuple(rng.randint(8, 50) for _ in range(size))
    match family:
        case "uncorrelated":
            values = tuple(rng.randint(8, 60) for _ in weights)
        case "strongly_correlated":
            values = tuple(weight + 12 for weight in weights)
        case "subset_sum":
            values = weights
        case _:
            raise ValueError(f"Unknown family: {family}")
    return Knapsack(weights, values, 9 * sum(weights) // 20)


def exact_via_dp(problem: Knapsack) -> int:
    """Independent descending-capacity DP to check the simulated support's optimum."""
    best = [0] * (problem.capacity + 1)
    for weight, value in zip(problem.weights, problem.values, strict=True):
        for load in range(problem.capacity, weight - 1, -1):
            best[load] = max(best[load], best[load - weight] + value)
    return best[problem.capacity]


def run(config: dict) -> list[dict]:
    rows = []
    seeds = range(config["first_seed"], config["first_seed"] + config["seed_count"])
    for family, size, seed in product(config["families"], config["sizes"], seeds):
        problem = instance(family, size, seed)
        optimum = exact_via_dp(problem)
        for initialization in ("qtg", "uniform"):
            support = make_qtg(problem, bias=config["bias"], uniform_feasible=initialization == "uniform")
            if support.optimum != optimum:
                raise RuntimeError(f"Feasible support differs from DP for {family}, n={size}, seed={seed}")
            for depth in config["depths"]:
                result = optimize(support, depth=depth, grid=config["grid"], eval_budget=config["eval_budget"])
                rows.append({
                    "family": family,
                    "items": size,
                    "seed": seed,
                    "initialization": initialization,
                    "depth": depth,
                    "capacity": problem.capacity,
                    "feasible_states": len(support.values),
                    "optimum": optimum,
                    "very_greedy": support.greedy_value,
                    "grid_evaluations": result.grid_evaluations,
                    "optimizer_evaluations": result.optimizer_evaluations,
                    **asdict(result.metrics),
                    "angles_gamma_beta": json.dumps(result.angles.tolist(), separators=(",", ":")),
                })
    return rows


METRICS = ("approximation_ratio", "p_optimal", "p_beat_greedy")


def grouped(rows: list[dict], config: dict) -> list[dict]:
    summary = []
    for family, size, mode, depth in product(
        config["families"], config["sizes"], ("qtg", "uniform"), config["depths"],
    ):
        cases = [row for row in rows if (row["family"], row["items"], row["initialization"], row["depth"])
                 == (family, size, mode, depth)]
        suboptimal = [row for row in cases if row["very_greedy"] < row["optimum"]]
        record = {"family": family, "items": size, "initialization": mode, "depth": depth,
                  "instances": len(cases), "vg_suboptimal_instances": len(suboptimal)}
        for metric in METRICS:
            selected = suboptimal if metric == "p_beat_greedy" else cases
            values = [row[metric] for row in selected]
            record[f"mean_{metric}"] = float(np.mean(values)) if values else None
            record[f"median_{metric}"] = float(np.median(values)) if values else None
        record["mean_very_greedy_ratio"] = float(np.mean([row["very_greedy"] / row["optimum"] for row in cases]))
        record["mean_evaluations"] = float(np.mean([
            row["grid_evaluations"] + row["optimizer_evaluations"] for row in cases
        ]))
        summary.append(record)
    return summary


def paired_differences(rows: list[dict], config: dict) -> list[dict]:
    rng = np.random.default_rng(config["first_seed"])
    results = []
    contrasts = [("qtg", depth, "uniform", depth) for depth in config["depths"]]
    contrasts.extend(("qtg", depth, "qtg", 0) for depth in config["depths"] if depth > 0 and 0 in config["depths"])
    for family, size, contrast in product(config["families"], config["sizes"], contrasts):
        left, left_depth, right, right_depth = contrast
        cases = {(row["seed"], row["initialization"], row["depth"]): row for row in rows
                 if (row["family"], row["items"]) == (family, size)}
        pairs = [(row, cases[seed, right, right_depth]) for (seed, mode, depth), row in cases.items()
                 if (mode, depth) == (left, left_depth)]
        for metric in METRICS:
            deltas = np.array([a[metric] - b[metric] for a, b in pairs
                               if metric != "p_beat_greedy" or a["very_greedy"] < a["optimum"]])
            if not deltas.size:
                continue
            sample_indices = rng.integers(deltas.size, size=(config["bootstrap_resamples"], deltas.size))
            ci_low, ci_high = np.quantile(deltas[sample_indices].mean(axis=1), [0.025, 0.975])
            results.append({
                "family": family, "items": size, "metric": metric, "paired_instances": len(deltas),
                "left": left, "left_depth": left_depth, "right": right, "right_depth": right_depth,
                "mean_difference": float(deltas.mean()), "ci_2.5%": float(ci_low), "ci_97.5%": float(ci_high),
            })
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(rows: list[dict], config: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.45), layout="constrained", sharex=True)
    colors = {"qtg": "#176b78", "uniform": "#b75326"}
    sizes = sorted(config["sizes"])
    depths = sorted(config["depths"])
    styles = [":", "--", "-"]
    for mode, (index, depth) in product(colors, enumerate(depths)):
        cells = [[row for row in rows if (row["items"], row["initialization"], row["depth"])
                  == (size, mode, depth)] for size in sizes]
        for metric, axis in zip(METRICS, axes, strict=True):
            means = []
            for cell in cells:
                values = [row[metric] for row in cell if metric != "p_beat_greedy" or row["very_greedy"] < row["optimum"]]
                means.append(float(np.mean(values)) if values else np.nan)
            label = "QTG" if mode == "qtg" else "Uniform feasible"
            axis.plot(sizes, means, color=colors[mode], linestyle=styles[index % len(styles)],
                      marker="o" if mode == "qtg" else "s", markersize=4, label=f"{label}, p={depth}")

    titles = ("Expected value / exact optimum", "Probability of an optimum", "Probability of beating Very Greedy")
    greedy_ratios = [float(np.mean([row["very_greedy"] / row["optimum"] for row in rows
                                  if row["items"] == size])) for size in sizes]
    axes[0].plot(sizes, greedy_ratios, color="#323b43", linestyle="-.", label="Very Greedy")
    for title, axis in zip(titles, axes, strict=True):
        axis.set(title=title, xlabel="Items", xticks=sizes, ylim=(0, None))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=min(4, len(labels)), fontsize=8, frameon=False)
    fig.savefig(output_dir / "ablation.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "ablation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("benchmark_config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows = run(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "runs.csv", rows)
    write_csv(args.output_dir / "summary.csv", grouped(rows, config))
    write_csv(args.output_dir / "paired_differences.csv", paired_differences(rows, config))
    plot(rows, config, args.output_dir)
    print(f"{len(rows)} runs across {len({(r['family'], r['items'], r['seed']) for r in rows})} paired instances")


if __name__ == "__main__":
    main()
