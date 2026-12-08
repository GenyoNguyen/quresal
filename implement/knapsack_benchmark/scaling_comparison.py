"""Collect the seven SKP methods evaluated on the shared scaling inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path

from .contract import probability
from .scaling_data import METRICS, SOURCE_FIELDS, official_row, pra_row, summarize


METHODS = (
    "qtg_moments_l2", "mohseni_copula_mps", "bucher_pra", "bucher_qce",
    "heuvel", "krajniak", "pawlewicz",
)


def index_by(rows: list[dict], key: str) -> dict[str, dict]:
    indexed = {row[key]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"Duplicate {key} in result stream")
    return indexed


def direct_row(row: dict) -> dict:
    return {
        "metrics": [row[key] for key in SOURCE_FIELDS.values()],
        "attempts": row["details"]["attempts"], "optimal_count": row["details"]["sample_optimal"],
        "runtime": row["solve_seconds"], "runtime_scope": "fit_and_statevector_evolution",
        "estimation": "exact_statevector_distribution",
    }


def classical_row(row: dict, case: dict, optimum: int) -> dict:
    selected = row["details"]["original_selection"]
    if selected is None:
        feasible, value = False, 0
    else:
        if any(type(bit) is not int or bit not in (0, 1) for bit in selected):
            raise ValueError("Classical solution must contain binary choices")
        load = sum(bit * weight for bit, weight in zip(selected, case["weights"], strict=True))
        value = sum(bit * profit for bit, profit in zip(selected, case["values"], strict=True))
        feasible = load <= case["capacity"]
        if value != row["objective_value"] or load != row["total_weight"]:
            raise ValueError(f"Incorrect decoded solution for {case['id']}")
    optimal = feasible and value == optimum
    if row["is_feasible"] != feasible or row["is_optimal"] != optimal or (feasible and value > optimum):
        raise ValueError(f"Inconsistent classical outcome for {case['id']}")
    return {
        "metrics": (value / optimum if feasible else 0.0, float(feasible),
                    float(feasible and 10 * value >= 9 * optimum), float(optimal)),
        "attempts": 1, "optimal_count": int(optimal),
        "runtime": row["solve_seconds"], "runtime_scope": "classical_solve",
        "estimation": "one_deterministic_solution",
    }


def compare(directory: Path) -> tuple[list[dict], list[dict]]:
    raw = (directory / "instances.json").read_bytes()
    cases = index_by(json.loads(raw), "id")
    expected_design = set(product((10, 14, 18, 22), ("uncorrelated", "strongly_correlated"), range(2026, 2029)))
    if {(len(row["weights"]), row["family"], row["seed"]) for row in cases.values()} != expected_design or len(cases) != 24:
        raise ValueError("The scaling design requires all 24 item-count, family, and seed combinations")

    def load(name: str):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    official = load("evaluation/results.json")
    pra = load("pra-evaluation/results.json")
    direct = load("qce-heuvel.json")
    classical_path = directory / "classical-results.json"
    classical = (
        load("classical-results.json") if classical_path.is_file()
        else load("classical-evaluation/results.json")["results"]
    )
    if direct["input_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError("QCE/Heuvel used a different benchmark inventory")

    references = {}
    for method in ("cp_sat", "load_dp"):
        indexed = index_by([row for row in official["results"] if row["method"] == method], "instance_id")
        if indexed.keys() != cases.keys():
            raise ValueError(f"Incomplete {method} reference inventory")
        for instance_id, row in indexed.items():
            value = row["value"]
            if row["status"] != "OPTIMAL" or type(value) is not int or value <= 0 or row["optimal_value"] != value:
                raise ValueError(f"Missing positive optimal reference for {instance_id}")
            if method == "cp_sat" and not math.isclose(row["upper_bound"], value, abs_tol=1e-6, rel_tol=0):
                raise ValueError(f"CP-SAT bound differs from its solution for {instance_id}")
            if references.setdefault(instance_id, value) != value:
                raise ValueError(f"DP differs from CP-SAT for {instance_id}")
    for report in (official, pra):
        sources = index_by(report["instances"], "id")
        if sources.keys() != cases.keys():
            raise ValueError("A solver used a different benchmark inventory")
        for instance_id, row in sources.items():
            shared = {**cases[instance_id], "optimal_value": references[instance_id]}
            if any(row[key] != shared[key] for key in ("weights", "values", "capacity", "optimal_value")):
                raise ValueError(f"A solver used different weights, values or optimum for {instance_id}")

    selected = [
        (row, official_row(row), row.get("training_evaluations", row.get("evaluations")))
        for row in official["results"] if row.get("depth") == 1 and row["method"] in METHODS
    ]
    selected.extend(
        (row, pra_row(row), row["training_evaluations"])
        for row in pra["results"] if row["depth"] == 1 and row["variant"] == "if_exact" and row["method"] == "bucher_pra"
    )
    direct_variants = {"bucher_qce": "if_xy", "heuvel": "slackless_fixed_greedy"}
    selected.extend(
        (row, direct_row(row), row["training_evaluations"])
        for row in direct["results"] if row["depth"] == 1 and direct_variants.get(row["method"]) == row["variant"]
    )
    classical_variants = {"krajniak": "hld", "pawlewicz": "mckp_exact"}
    for row in classical:
        if classical_variants.get(row["method"]) == row["variant"]:
            instance_id = row["instance_id"]
            selected.append((row, classical_row(row, cases[instance_id], references[instance_id]), None))

    instance_rows = []
    groups = defaultdict(list)
    observed = set()
    for row, outcome, training in selected:
        instance_id, method = row["instance_id"], row["method"]
        case, optimum = cases[instance_id], references[instance_id]
        key = (instance_id, method)
        if key in observed or row["optimal_value"] != optimum:
            raise ValueError(f"Duplicate result or wrong optimum: {key}")
        observed.add(key)
        metrics = [probability(metric, label) for metric, label in zip(outcome["metrics"], METRICS, strict=True)]
        ratio, feasible, near, optimal = metrics
        if ratio > feasible + 1e-9 or not optimal <= near + 1e-9 or not near <= feasible + 1e-9:
            raise ValueError(f"Inconsistent per-attempt metrics: {key}")
        attempts, count = outcome["attempts"], outcome["optimal_count"]
        expected_attempts = 1 if method in classical_variants else 1024
        if attempts != expected_attempts or type(count) is not int or not 0 <= count <= attempts:
            raise ValueError(f"Unexpected attempt count: {key}")
        depth, size, family = row.get("depth"), len(case["weights"]), case["family"]
        for dimension in ((size, "all"), (size, family), ("all", "all")):
            groups[(*dimension, method, depth)].append({**outcome, "metrics": metrics})
        instance_rows.append({
            "instance_id": instance_id, "items": size, "family": family, "seed": case["seed"],
            "capacity": case["capacity"], "optimal_value": optimum, "method": method, "depth": depth,
            **dict(zip(METRICS, metrics, strict=True)), "attempts": attempts, "optimal_count": count,
            "estimation": outcome["estimation"], "runtime_seconds": outcome["runtime"],
            "runtime_scope": outcome["runtime_scope"], "training_evaluations": training,
            "objective_value": row.get("objective_value"), "is_optimal": row.get("is_optimal"),
        })
    missing = set(product(cases, METHODS)) - observed
    if missing:
        raise ValueError(f"Missing paired results: {sorted(missing)}")

    order = {method: index for index, method in enumerate(METHODS)}
    instance_rows.sort(key=lambda row: (row["items"], row["family"], row["seed"], order[row["method"]]))
    return instance_rows, summarize(groups)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scaling-dir", type=Path, required=True)
    args = parser.parse_args()
    instances, groups = compare(args.scaling_dir)
    write_csv(args.scaling_dir / "seven-per-instance.csv", instances)
    write_csv(args.scaling_dir / "seven-by-size.csv", groups)


if __name__ == "__main__":
    main()
