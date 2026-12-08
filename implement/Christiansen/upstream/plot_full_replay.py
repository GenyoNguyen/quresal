"""Plot the fresh compressed benchmark and archived expectation ratios."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    styles = [
        ("qtg", 1, "#1b6672", "QTG, p=1"),
        ("copula", 1, "#b44b36", "Copula, p=1"),
        ("copula", 5, "#785298", "Copula, p=5"),
        ("copula", 10, "#687238", "Copula, p=10"),
    ]
    data = {}
    for method in ("qtg", "copula"):
        with (args.input_dir / f"{method}-compressed.csv").open(newline="", encoding="utf-8") as handle:
            data[method] = sorted(csv.DictReader(handle), key=lambda row: int(row["items"]))

    fig, (ratio, success) = plt.subplots(1, 2, figsize=(9, 4.1), sharex=True, layout="constrained")
    for method, depth, color, label in styles:
        cases = [row for row in data[method] if int(row.get("depth", 1)) == depth]
        numbers = [int(row["items"]) for row in cases]
        ratio.plot(numbers, [float(row["expected_ratio"]) for row in cases], color=color, label=label)
        ratio.plot(numbers, [float(row["archived_expected_ratio"]) for row in cases], color=color,
                   linestyle=":", linewidth=1)
        nontrivial = [row for row in cases if int(row["very_greedy_value"]) < int(row["optimum"])]
        success.plot([int(row["items"]) for row in nontrivial],
                     [float(row["p_beat_very_greedy"]) for row in nontrivial], color=color)

    ratio.set_title("Expected value / exact optimum\nSolid: fresh run  ·  Dotted: archived")
    success.set_title("Probability of beating Very Greedy\nCases with a suboptimal greedy solution")
    for axis in (ratio, success):
        axis.set(xlabel="Items", ylim=(0, 1.05), xticks=range(5, 36, 5))
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    handles, labels = ratio.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
