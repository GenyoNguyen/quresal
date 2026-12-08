"""Generate and summarize the fixed synthetic SKP scaling study."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean, median

from .contract import probability


METRICS = ("R", "PF", "P90", "P_star")
PRA_ATTEMPTS = 1024
PRA_SAMPLING_SEED = 2026
SOURCE_FIELDS = {
    "R": "expected_value_ratio_per_attempt", "PF": "p_feasible",
    "P90": "p90_per_attempt", "P_star": "p_opt_per_attempt",
}


def cases() -> list[dict]:
    from ..Christiansen.benchmark import instance

    result = []
    for n, (family, code), seed in product(
        (10, 14, 18, 22), (("uncorrelated", "U"), ("strongly_correlated", "S")), range(2026, 2029)
    ):
        case = instance(family, n, seed)
        result.append({
            "id": f"scale-{n}-{code}-{seed}",
            "collection": "synthetic_scaling",
            "family": family,
            "seed": seed,
            "weights": case.weights,
            "values": case.values,
            "capacity": case.capacity,
        })
    return result


def write_json(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def official_row(row: dict) -> dict:
    if row["kind"] == "classical":
        value, optimum = row["value"], row["optimal_value"]
        if value is None or optimum <= 0:
            raise ValueError("Expected a known positive optimum and a classical solution")
        return {
            "metrics": (value / optimum, 1.0, float(10 * value >= 9 * optimum), float(value == optimum)),
            "attempts": 1, "optimal_count": int(value == optimum),
            "runtime": row["seconds"], "runtime_scope": "classical_solve",
            "estimation": "one_deterministic_solution",
        }

    return {
        "metrics": [row[key] for key in SOURCE_FIELDS.values()],
        "attempts": row["attempts"], "optimal_count": row["optimal_count"],
        "runtime": None, "runtime_scope": None,
        "estimation": (
            "exact_R_PF_and_sampled_P90_P_star" if row.get("ratio_source") == "exact_load_moments"
            else "sampled"
        ),
    }


def pra_row(row: dict) -> dict:
    if row["variant"] != "if_exact":
        raise ValueError("This summary is limited to the exact indicator without QPE")
    # Only the exact-optimum event is needed to count optimal shots.
    p_opt = probability(row["p_opt_per_attempt"], "p_opt_per_attempt")
    rng = Random(f"{PRA_SAMPLING_SEED}:{row['instance_id']}:{row['depth']}")
    optimal_count = sum(rng.random() < p_opt for _ in range(PRA_ATTEMPTS))
    return {
        "metrics": [row[key] for key in SOURCE_FIELDS.values()],
        "attempts": PRA_ATTEMPTS, "optimal_count": optimal_count,
        "runtime": row["worker_wall_seconds"], "runtime_scope": "pra_worker_end_to_end",
        "estimation": "exact_statevector_distribution",
    }


def grouped_rows(report: dict, pra_report: dict | None) -> dict:
    official_cases = {row["id"]: row for row in report["instances"]}
    groups = defaultdict(list)

    def add(row: dict, summary: dict, method: str) -> None:
        case = official_cases[row["instance_id"]]
        size = len(case["weights"])
        for key in ((size, "all"), (size, case["family"]), ("all", "all")):
            groups[(*key, method, row.get("depth"))].append(summary)

    for result in report["results"]:
        add(result, official_row(result), result["method"])

    if pra_report is not None:
        for case in pra_report["instances"]:
            original = official_cases[case["id"]]
            if any(case[k] != original[k] for k in ("weights", "values", "capacity", "optimal_value")):
                raise ValueError(f"PRA used different problem data: {case['id']}")
        for result in pra_report["results"]:
            add(result, pra_row(result), "bucher_pra_if_exact")
    return groups


def summarize(groups: dict) -> list[dict]:
    def sort_key(key: tuple) -> tuple:
        size, family, method, depth = key
        return (float("inf") if size == "all" else size, family, method, -1 if depth is None else depth)

    rows = []
    for key in sorted(groups, key=sort_key):
        size, family, method, depth = key
        group = groups[key]
        counts = [row["optimal_count"] for row in group if row["optimal_count"] is not None]
        times = [row["runtime"] for row in group if row["runtime"] is not None]
        rows.append({
            "items": size, "family": family, "method": method, "depth": depth, "cases": len(group),
            **dict(zip(METRICS, map(mean, zip(*(row["metrics"] for row in group))), strict=True)),
            "attempts_per_case": group[0]["attempts"],
            "instances_with_optimal_hit": sum(count > 0 for count in counts) if counts else None,
            "optimal_hits": sum(counts) if counts else None,
            "estimation": group[0]["estimation"],
            "median_runtime_seconds": median(times) if times else None,
            "runtime_scope": group[0]["runtime_scope"],
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    generate = modes.add_parser("generate", help="write the fixed benchmark inputs")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--pra-output", type=Path, help="write the same cases in the PRA runner format")
    aggregate = modes.add_parser("summary", help="write macro metrics by item count and family")
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--evaluation", type=Path, required=True)
    aggregate.add_argument("--pra-evaluation", type=Path)
    args = parser.parse_args()
    if args.mode == "generate":
        data = cases()
        write_json(args.output, data)
        if args.pra_output:
            keys = ("id", "weights", "values", "capacity")
            write_json(args.pra_output, [{key: case[key] for key in keys} for case in data])
        return

    report = json.loads(args.evaluation.read_text(encoding="utf-8"))
    pra_report = json.loads(args.pra_evaluation.read_text(encoding="utf-8")) if args.pra_evaluation else None
    rows = summarize(grouped_rows(report, pra_report))
    with args.output.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
