"""Evaluate the published C replay's printed angles with the Python simulator."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from urllib.request import urlopen

from upstream.replay import COMMIT

from .qtg import Knapsack, evaluate, evolve, make_qtg


def read_instance(instance: str, checkout: Path | None) -> Knapsack:
    if not re.fullmatch(r"n_[\w.]+", instance):
        raise ValueError(f"invalid instance name {instance!r}")
    relative_path = Path("instances", instance, "test.in")
    if checkout is None:
        url = f"https://raw.githubusercontent.com/Damuna/QAOA-with-Grover-mixer/{COMMIT}/{relative_path.as_posix()}"
        with urlopen(url, timeout=30) as response:
            content = response.read().decode("utf-8")
    else:
        content = (checkout / relative_path).read_text(encoding="utf-8")

    size, *items, capacity = content.splitlines()
    if len(items) != int(size):
        raise ValueError(f"unexpected item count for {instance}")
    ids, values, weights = zip(*(map(int, row.split()) for row in items))
    if ids != tuple(range(len(items))):
        raise ValueError(f"unexpected item indices for {instance}")
    return Knapsack(weights, values, int(capacity))


def compare(row: dict[str, str], checkout: Path | None) -> dict:
    problem = read_instance(row["instance"], checkout)
    support = make_qtg(problem, int(row["qtg_bias"]))
    expected = tuple(int(row[field]) for field in ("basis_states", "optimum_combo", "very_greedy_value"))
    observed = (len(support.masks), support.optimum, support.greedy_value)
    if observed != expected:
        raise ValueError(f"support size, optimum, or very-greedy value differs for {row['instance']}")

    gammas = list(map(float, row["gamma_printed"].split(",")))
    betas = list(map(float, row["beta_printed"].split(",")))
    angles = list(zip(gammas, betas, strict=True))
    metrics = evaluate(support, evolve(support, angles))
    return {
        "items": len(problem.weights),
        "instance": row["instance"],
        "bias": row["qtg_bias"],
        "feasible_states": len(support.masks),
        "optimum": support.optimum,
        "very_greedy_value": support.greedy_value,
        "c_expected_ratio": row["expected_ratio"],
        "python_expected_ratio": f"{metrics.approximation_ratio:.10f}",
        "c_p_beat_vg": row["p_beat_very_greedy"],
        "python_p_beat_vg": f"{metrics.p_beat_greedy:.10f}",
        "python_p_optimal": f"{metrics.p_optimal:.10f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=Path(__file__).parents[1] / "upstream/replay.csv")
    parser.add_argument("--checkout", type=Path, help="read instances from a local checkout of the pinned commit")
    args = parser.parse_args()
    try:
        with args.replay.open(newline="", encoding="utf-8") as handle:
            rows = [compare(row, args.checkout) for row in csv.DictReader(handle) if row["method"] == "qtg"]
        if not rows:
            raise ValueError("the replay CSV contains no QTG cases")
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
