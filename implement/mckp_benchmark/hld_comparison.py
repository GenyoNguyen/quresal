"""Compare the Pisinger and Krajniak small-instance panels on the same metrics."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .__main__ import write_csv


def comparison(directory: Path) -> tuple[list[dict], list[dict]]:
    sources = {
        "pisinger_mckp": directory / "mckp/results.json",
        "hld_mckp": directory / "hld-generated/mandatory/results.json",
        "hld_smckp": directory / "hld-generated/selective/results.json",
    }
    sampled, classical = defaultdict(list), defaultdict(list)
    for panel, path in sources.items():
        report = json.loads(path.read_text(encoding="utf-8"))
        instances = {case["id"]: case for case in report["instances"]}
        reference = {row["instance_id"]: row["best_value"] for row in report["results"]
                     if row["method"] == "cp_sat"}
        if reference.keys() != instances.keys():
            raise ValueError(f"{path}: missing independent optimum")
        counts = defaultdict(set)
        for row in report["results"]:
            case = instances[row["instance_id"]]
            optimum = reference[case["id"]]
            method = row["method"]
            if row["optimal_value"] != optimum or case["id"] in counts[method]:
                raise ValueError(f"{path}: inconsistent reference or duplicate result for {case['id']}")
            counts[method].add(case["id"])
            strata = [
                ("all", "all"),
                ("groups", str(len(case["groups"]))),
                ("correlation", case["generator"]["correlation"]),
            ]
            if "f" in case["generator"]:
                strata.append(("budget_factor", format(case["generator"]["f"], ".2f")))
            if row["solver_type"] == "classical":
                for dimension, level in strata:
                    classical[panel, dimension, level, method].append(row)
                continue
            p_f = row["p_feasible"]
            profit = row["expected_feasible_profit"]
            p_opt, p90 = row["p_opt_per_attempt"], row["p_90"]
            if not (0 <= p_opt <= p90 + 1e-9 and 0 <= p90 <= p_f + 1e-9 and 0 <= p_f <= 1):
                raise ValueError(f"{path}: inconsistent probabilities for {case['id']}")
            ratio = p_f * (profit or 0.0) / optimum if optimum else None
            for dimension, level in strata:
                sampled[panel, dimension, level, method].append((row, ratio))
        if any(ids != instances.keys() for ids in counts.values()):
            raise ValueError(f"{path}: incomplete coverage in a method")

    quantum_rows = []
    for (panel, dimension, level, method), values in sorted(sampled.items()):
        rows, ratios = zip(*values, strict=True)
        defined = [r for r in ratios if r is not None]
        attempts = {r["attempts"] for r in rows}
        if len(attempts) != 1:
            raise ValueError(f"Inconsistent sample budget in {panel}/{dimension}/{level}/{method}")
        quantum_rows.append({
            "panel": panel, "dimension": dimension, "level": level, "method": method,
            "depth": rows[0]["depth"], "instances": len(rows),
            "instances_with_defined_ratio": len(defined), "mean_r": mean(defined) if defined else None,
            "mean_p_feasible": mean(r["p_feasible"] for r in rows),
            "mean_p90": mean(r["p_90"] for r in rows),
            "mean_p_opt": mean(r["p_opt_per_attempt"] for r in rows),
            "attempts": attempts.pop(),
            "instances_with_optimum": sum(r["reached_optimum"] for r in rows),
            "median_best_gap_pct": median(
                r["best_gap_pct"] for r in rows if r["best_gap_pct"] is not None
            ) if any(r["best_gap_pct"] is not None for r in rows) else None,
        })
    classical_rows = [{
        "panel": panel, "dimension": dimension, "level": level, "method": method,
        "instances": len(rows), "instances_optimal": sum(row["reached_optimum"] for row in rows),
        "mean_gap_pct": mean(row["best_gap_pct"] for row in rows),
        "median_gap_pct": median(row["best_gap_pct"] for row in rows),
    } for (panel, dimension, level, method), rows in sorted(classical.items())]
    return quantum_rows, classical_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    args = parser.parse_args()
    quantum, classical = comparison(args.evaluation_dir)
    output = args.evaluation_dir / "hld-generated"
    write_csv(output / "comparison.csv", quantum)
    write_csv(output / "classical.csv", classical)


if __name__ == "__main__":
    main()
