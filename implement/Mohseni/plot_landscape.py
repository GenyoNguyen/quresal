"""Plot the first-layer objective grid emitted by copula_qaoa.py."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("example-p1.json"))
    parser.add_argument("--landscape", type=Path, default=Path("example-landscape.csv"))
    parser.add_argument("--output", type=Path, default=Path("landscape.pdf"))
    args = parser.parse_args()

    result = json.loads(args.metrics.read_text(encoding="utf-8"))
    optimum = result["exact_optimum"]["value"]
    value_gcd = math.gcd(*result["instance"]["values"])
    if optimum <= 0:
        parser.error("plot normalization requires a positive exact optimum")
    data = np.loadtxt(args.landscape, delimiter=",", skiprows=1, ndmin=2)
    if data.shape[1] != 4 or not np.isfinite(data).all():
        parser.error("expected a finite CSV grid with theta, beta, gamma and score")

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.1), layout="constrained", sharey=True)
    vmax = max(0.2, np.ceil(5 * data[:, 3].max() / optimum) / 5)
    ticks = [0, 0.25, 0.5, 0.75, 1]
    labels = ["0", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"]
    gamma_labels = labels if value_gcd == 1 else [
        "0", rf"$\pi/{4 * value_gcd}$", rf"$\pi/{2 * value_gcd}$",
        rf"$3\pi/{4 * value_gcd}$", rf"$\pi/{value_gcd}$",
    ]
    for ax, mixer in zip(axes, result["mixers"], strict=True):
        theta = mixer["theta"]
        subset = data[data[:, 0] == theta]
        beta, row = np.unique(subset[:, 1] / np.pi, return_inverse=True)
        gamma, column = np.unique(subset[:, 2] / (np.pi / value_gcd), return_inverse=True)
        grid = result["grid_size_per_angle"]
        if len(beta) != grid or len(gamma) != grid or len(set(zip(row, column))) != grid**2:
            parser.error(f"incomplete first-layer grid for theta={theta}")
        score = np.empty((grid, grid))
        score[row, column] = subset[:, 3] / optimum
        # Copy the periodic endpoint so the final cell reaches the axis.
        heatmap = ax.pcolormesh(np.r_[gamma, 1], np.r_[beta, 1], np.pad(score, (0, 1), mode="wrap"),
                                shading="nearest", cmap="cividis", vmin=0, vmax=vmax, rasterized=True)
        best = mixer["layers"][0]
        ax.scatter(best["gamma"] / (np.pi / value_gcd), best["beta"] / np.pi, marker="*", s=115, c="#df4f31",
                   edgecolor="white", linewidth=0.8, zorder=3, clip_on=False)
        ax.set_xticks(ticks, gamma_labels)
        ax.set_yticks(ticks, labels)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"$\gamma$", title=rf"$\theta={theta}$")
        ax.set_box_aspect(1)
    axes[0].set_ylabel(r"$\beta$")
    colorbar = fig.colorbar(heatmap, ax=axes, fraction=0.046, pad=0.04, ticks=np.linspace(0, vmax, 5),
                            format=PercentFormatter(1, decimals=0))
    colorbar.set_label(r"$\mathbb{E}[V(X)\,\mathbf{1}_{F}(X)]/V^*$", labelpad=7)
    fig.savefig(args.output, dpi=240, metadata={"Title": "Copula-QAOA depth-one objective landscape"})
    plt.close(fig)


if __name__ == "__main__":
    main()
