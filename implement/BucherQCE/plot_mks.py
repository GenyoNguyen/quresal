"""Plot archived and refitted optimum probabilities for the 20 MKS scenarios."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter


RESULTS = Path(__file__).resolve().parent / "results"
DEPTHS = (5, 10)
SCENARIOS = range(20)
ARCHIVE = "#135F8A"
REFIT = "#B2452B"
INK = "#172A36"
MUTED = "#526571"


def read_series(path: Path, fields: tuple[str, ...], **filters: str) -> dict:
    series = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if any(row[key] != value for key, value in filters.items()):
                continue
            number = Path(row["instance"]).stem.removeprefix("scenario_")
            if not number.isdecimal() or int(number) not in SCENARIOS:
                continue
            depth = int(row["depth"])
            if depth not in DEPTHS:
                continue
            key = (depth, int(number))
            if key in series:
                raise ValueError(f"Duplicate row for p={depth}, scenario {number} in {path}")
            series[key] = tuple(float(row[field]) for field in fields)

    missing = [(p, x) for p in DEPTHS for x in SCENARIOS if (p, x) not in series]
    if missing:
        raise ValueError(f"Missing (depth, scenario) rows in {path}: {missing}")
    return series


def draw(replay: dict, summary: dict, destination: Path) -> None:
    pvalues = np.array([x for values in replay.values() for x in values])
    fit_values = np.array(list(summary.values()))
    if (
        not np.isfinite(pvalues).all()
        or not np.isfinite(fit_values).all()
        or (fit_values[:, 0] > fit_values[:, 1]).any()
        or (fit_values[:, 1] > fit_values[:, 2]).any()
    ):
        raise ValueError("All probabilities must be finite and ordered by quantile")
    nonnegative = np.concatenate((pvalues, fit_values[:, :3].ravel()))
    if (nonnegative < 0).any() or (nonnegative > 1 + 1e-12).any():
        raise ValueError("Probabilities must be between zero and one")
    positive = nonnegative[nonnegative > 0]
    min_positive = positive.min() if positive.size else 1e-8
    floor = float(np.clip(10 ** np.floor(np.log10(min_positive)), 1e-8, 1e-2))
    clipped = (nonnegative < floor).any()
    seed_counts = sorted({int(n) for n in fit_values[:, 3]})
    seed_label = f"{seed_counts[0]} seeds" if len(seed_counts) == 1 else "multiple seeds"

    style = {
        "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    }
    with mpl.rc_context(style):
        fig, panels = plt.subplots(2, 1, figsize=(8.5, 5.8), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.112, right=0.98, top=0.797, bottom=0.152, hspace=0.32)
        fig.text(0.112, 0.943, "Optimal-solution probability across knapsack scenarios", size=15, weight="bold")
        fig.supylabel(r"Optimal-solution probability $P^*$", x=0.027, size=10)
        x = np.arange(len(SCENARIOS))
        for panel, depth in zip(panels, DEPTHS, strict=True):
            archive = np.array([replay[(depth, scenario)][0] for scenario in SCENARIOS])
            q25, median, q75, _ = np.array([summary[(depth, scenario)] for scenario in SCENARIOS]).T
            refit = np.maximum(median, floor)

            panel.set_yscale("log")
            panel.set_ylim(floor / 1.8, 1.8)
            panel.set_xlim(-0.55, 19.55)
            panel.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
            panel.yaxis.set_minor_formatter(NullFormatter())
            panel.tick_params(axis="both", which="both", length=0)
            panel.set_axisbelow(True)
            panel.axvspan(-0.55, 9.5, color="#F0F4F6", zorder=-1)
            panel.axvline(9.5, color="#A6B7C1", linewidth=0.7, zorder=1)
            panel.grid(axis="y", which="major", color="#CDD8DE", linewidth=0.55)
            for edge in ("right", "top", "left"):
                panel.spines[edge].set_visible(False)
            panel.spines["bottom"].set_color("#A6B7C1")
            panel.text(0, 1.051, rf"$p={depth}$", transform=panel.transAxes, size=10, weight="bold")
            if depth == DEPTHS[0]:
                for centre, title in ((4.5, "Single knapsack"), (14.5, "Multiple knapsacks")):
                    panel.text(centre, 1.051, title, color=MUTED, transform=panel.get_xaxis_transform(), ha="center")

            points = panel.plot(x - 0.16, np.maximum(archive, floor), "o", mfc="white", mec=ARCHIVE,
                                mew=1.2, ms=4.8, label="Replay of published angles", zorder=3)[0]
            intervals = panel.errorbar(x + 0.16, refit,
                                       yerr=(refit - np.maximum(q25, floor), np.maximum(q75, floor) - refit),
                                       fmt="D", color=REFIT, ms=4.3, elinewidth=1.1, capsize=2, zorder=4,
                                       label=f"Independent BFGS, median and IQR ({seed_label})")
            points.set_markevery(np.flatnonzero(archive >= floor).tolist())
            intervals.lines[0].set_markevery(np.flatnonzero(median >= floor).tolist())
            for xvals, values, color in ((x - 0.16, archive, ARCHIVE), (x + 0.16, median, REFIT)):
                mask = values < floor
                panel.plot(xvals[mask], np.full(mask.sum(), floor), "v", color=color, ms=5.2, zorder=5)

        panels[-1].set_xticks(x)
        panels[-1].set_xlabel("Scenario index", labelpad=7)
        fig.legend(handles=(points, intervals), loc="upper left", bbox_to_anchor=(0.109, 0.911),
                   frameon=False, ncol=2, borderaxespad=0, columnspacing=2)
        note = "Bucher et al. (IEEE QCE 2025), Aqarios scenarios 0–19. Whiskers span the 25th to 75th percentiles."
        if clipped:
            log_floor = int(round(np.log10(floor)))
            note += f"\nValues below $10^{{{log_floor}}}$ are shown at the log-scale floor. Triangles mark clipped point estimates."
        fig.text(0.112, 0.022, note, size=7.5, color=MUTED, linespacing=1.35)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=RESULTS / "upstream_replay_multi_knapsack.csv")
    parser.add_argument("--summary", type=Path, default=RESULTS / "mks_summary.csv")
    parser.add_argument("--out", type=Path, default=RESULTS / "mks_depth_comparison.pdf")
    args = parser.parse_args()
    replay = read_series(args.replay, ("p_opt_replay",), status="matched")
    summary = read_series(args.summary, ("p_opt_q25", "p_opt_median", "p_opt_q75", "seeds"), method="IF+XY")
    draw(replay, summary, args.out)


if __name__ == "__main__":
    main()
