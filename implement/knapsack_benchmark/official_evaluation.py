"""Evaluate unmodified SKP cases from public benchmark releases."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np
from ortools.sat.python import cp_model

from ..mckp_benchmark.__main__ import write_csv

QTG_CELL_UPDATES = 100_000_000
DP_MAX_CAPACITY = 2_000_000
QTG_GRID = 24
COPULA_GRID = 5
COPULA_TRAIN_SHOTS = 128
CP_SAT_TIME_LIMIT = 10.0


def validated_data(row: dict, path: Path) -> tuple[list[int], list[int], int]:
    # Avoid the sparse DP in read_instance; this cohort uses the bounded-load
    # dense DP below. Validate the integer original decisions here.
    weights, values, budget = (row[key] for key in ("weights", "values", "capacity"))
    if (
        not isinstance(weights, list) or not isinstance(values, list)
        or len(weights) != len(values) or not weights
        or any(type(value) is not int or value <= 0 for value in (*weights, *values, budget))
        or sum(values) >= 2**53 or sum(weights) >= 2**53
    ):
        raise ValueError(f"{path}: invalid positive integer SKP data for {row['id']}")
    return weights, values, budget


def dense_dp(weights: list[int], values: list[int], capacity: int) -> int:
    capacity = min(capacity, sum(weights))
    if capacity > DP_MAX_CAPACITY:
        raise ValueError(f"DP capacity {capacity} exceeds the configured limit {DP_MAX_CAPACITY}")
    best = np.zeros(capacity + 1, dtype=np.int64)
    for weight, value in zip(weights, values, strict=True):
        if weight <= capacity:
            best[weight:] = np.maximum(best[weight:], best[:-weight] + value)
    return int(best[-1])


def run_cp_sat(weights: list[int], values: list[int], capacity: int) -> dict:
    model = cp_model.CpModel()
    bits = [model.new_bool_var(f"x_{i}") for i in range(len(weights))]
    weight = sum(w * bit for w, bit in zip(weights, bits, strict=True))
    reward = sum(v * bit for v, bit in zip(values, bits, strict=True))
    model.add(weight <= capacity)
    model.maximize(reward)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = CP_SAT_TIME_LIMIT
    start = perf_counter()
    status = solver.solve(model)
    elapsed = perf_counter() - start
    found = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return {
        "method": "cp_sat", "kind": "classical", "status": solver.status_name(status),
        "value": solver.value(reward) if found else None,
        "cost": solver.value(weight) if found else None,
        "upper_bound": solver.best_objective_bound if found else None,
        "seconds": elapsed,
    }


def greedy_rows(weights: list[int], values: list[int], capacity: int) -> list[dict]:
    rows = []
    for method in ("lazy_greedy", "very_greedy"):
        total_weight = total_value = 0
        start = perf_counter()
        order = sorted(range(len(weights)), key=lambda i: Fraction(values[i], weights[i]), reverse=True)
        for i in order:
            if total_weight + weights[i] <= capacity:
                total_weight += weights[i]
                total_value += values[i]
            elif method == "lazy_greedy":
                break
        rows.append({
            "method": method, "kind": "classical", "status": "FEASIBLE", "value": total_value,
            "cost": total_weight, "seconds": perf_counter() - start,
        })
    return rows


def check_sampling(row: dict, weights: list[int], values: list[int], capacity: int, optimum: int) -> dict:
    p_feasible, p90, p_opt = (row[key] for key in ("p_feasible", "p90_per_attempt", "p_opt_per_attempt"))
    if not 0 <= p_opt <= p90 <= p_feasible <= 1:
        raise ValueError(f"Inconsistent probabilities from {row['method']}")
    best = row["best_value"]
    bits = row["best_bits"]
    if best is None:
        return row
    if isinstance(bits, list) and all(type(bit) is int and bit in (0, 1) for bit in bits):
        bits = "".join(map(str, bits))
    if not isinstance(bits, str) or len(bits) != len(weights) or set(bits) - {"0", "1"}:
        raise ValueError(f"Invalid decoded decision from {row['method']}")
    chosen = [i for i, bit in enumerate(bits) if bit == "1"]
    if (
        sum(weights[i] for i in chosen) != row["best_cost"] or row["best_cost"] > capacity
        or sum(values[i] for i in chosen) != best or best > optimum
        or (best == optimum) != (row["optimal_count"] > 0)
    ):
        raise ValueError(f"Incorrectly scored decoded decision from {row['method']}")
    return {**row, "best_bits": bits, "best_gap_pct": 100 * (optimum - best) / optimum if optimum else 0.0}


def evaluate_dataset(raw: list[dict], source: Path, args: argparse.Namespace) -> dict:
    instances, results, omitted = [], [], []
    for instance in raw:
        weights, values, capacity = validated_data(instance, source)
        label = instance["id"]
        start = perf_counter()
        best = dense_dp(weights, values, capacity)
        dp = {"method": "load_dp", "kind": "classical", "status": "OPTIMAL", "value": best,
              "seconds": perf_counter() - start}
        archived = instance.get("published_optimal_value")
        if archived is not None and best != archived:
            raise ValueError(f"{label}: exact DP disagrees with archive ({best} vs {archived})")
        cp_sat = run_cp_sat(weights, values, capacity)
        if cp_sat["status"] == "OPTIMAL" and (
            cp_sat["value"] != best or not math.isclose(
                cp_sat["upper_bound"], best, abs_tol=1e-6, rel_tol=0
            )
        ):
            raise ValueError(f"{label}: CP-SAT disagrees with DP")
        rows = [dp, cp_sat, *greedy_rows(weights, values, capacity)]
        for row in rows:
            value = row["value"]
            if value is not None:
                if value > best or (row.get("cost") is not None and row["cost"] > capacity):
                    raise ValueError(f"{label}: invalid decoded result from {row['method']}")
                row["gap_pct"] = (100 * (best - value) / best) if best else 0.0

        if not args.only_classical:
            from ..Mohseni.official_mps import evaluate as evaluate_copula
            copula = evaluate_copula(
                weights, values, capacity, best, grid=COPULA_GRID, train_shots=COPULA_TRAIN_SHOTS,
                attempts=args.attempts, seed=args.seed,
            )
            samplers = list(copula)
            # The exact p=1 moment DP is pseudo-polynomial in the capacity.
            weight_unit = math.gcd(*weights)
            capacity_cells = min(capacity, sum(weights)) // weight_unit + 1
            cell_updates = len(weights) * capacity_cells * QTG_GRID
            if cell_updates <= QTG_CELL_UPDATES:
                from ..Christiansen.official_qtg import evaluate as evaluate_qtg
                qtg = evaluate_qtg(
                    weights, values, capacity, best, grid=QTG_GRID, attempts=args.attempts, seed=args.seed,
                )
                _, qtg_scaled = evaluate_qtg(
                    weights, values, capacity, best, grid=QTG_GRID, attempts=args.attempts, seed=args.seed,
                    phase_scale="l2",
                )
                samplers.extend([*qtg, qtg_scaled])
            else:
                omitted.append({"instance_id": label, "method": "qtg", "cell_updates": cell_updates})
            rows.extend({
                **check_sampling(row, weights, values, capacity, best), "kind": "quantum_simulation",
            } for row in samplers)
        instances.append({**instance, "optimal_value": best})
        results.extend({
            "instance_id": label, "collection": instance["collection"], "family": instance["family"],
            "items": len(weights), "capacity": capacity, "optimal_value": best, **row,
        } for row in rows)
        print(f"{label}: {len(weights)} items, optimum {best}, {len(rows)} results", flush=True)
    return {
        "problem_type": "knapsack_01",
        "protocol": {"attempts": args.attempts, "seed": args.seed, "qtg_grid": QTG_GRID,
                     "copula_grid": COPULA_GRID, "copula_train_shots": COPULA_TRAIN_SHOTS,
                     "qtg_cell_update_limit": QTG_CELL_UPDATES, "cp_sat_time_limit_s": CP_SAT_TIME_LIMIT},
        "instances": instances, "results": results, "omitted": omitted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--attempts", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--collection", choices=("KPLIB", "Jooken"))
    parser.add_argument("--only-classical", action="store_true")
    args = parser.parse_args()
    if args.attempts < 1 or args.seed < 0 or args.output_dir.exists():
        parser.error("use positive attempts, a nonnegative seed and a new output directory")
    raw = json.loads(args.instances.read_text(encoding="utf-8"))
    if args.collection:
        raw = [row for row in raw if row["collection"] == args.collection]
    if not raw or len({row["id"] for row in raw}) != len(raw):
        parser.error("supply at least one instance and use unique ids")
    report = evaluate_dataset(raw, args.instances, args)
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "results.csv", report["results"])


if __name__ == "__main__":
    main()
