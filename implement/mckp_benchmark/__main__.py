"""Benchmark exactly-one multiple-choice knapsack solvers on shared instances."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean, median

from .classical import run_classical, solve_cp_sat
from .quantum import run_quantum


@dataclass(frozen=True)
class MCKP:
    id: str
    groups: tuple[tuple[tuple[int, int], ...], ...]
    capacity: int
    optimal_value: int | None = None

    @classmethod
    def read(cls, raw: dict) -> MCKP:
        if not isinstance(raw, dict):
            raise ValueError("Each instance must be a JSON object")
        label, groups, capacity = (raw.get(key) for key in ("id", "groups", "capacity"))
        if not isinstance(label, str) or not label.strip():
            raise ValueError("Each instance needs a nonempty id")
        if type(capacity) is not int or capacity < 0:
            raise ValueError(f"{label}: capacity must be a nonnegative integer")
        if not isinstance(groups, list) or not groups:
            raise ValueError(f"{label}: expected a nonempty list of groups")
        for group in groups:
            if not isinstance(group, list) or not group:
                raise ValueError(f"{label}: every group needs at least one option")
            if any(
                not isinstance(option, list) or len(option) != 2
                or any(type(entry) is not int or entry < 0 for entry in option)
                for option in group
            ):
                raise ValueError(f"{label}: options must be [weight, value] nonnegative integer pairs")
        if sum(min(weight for weight, _ in group) for group in groups) > capacity:
            raise ValueError(f"{label}: capacity is smaller than the mandatory minimum weight")
        if max(capacity, sum(weight + value for group in groups for weight, value in group)) >= 2**53:
            raise ValueError(f"{label}: instance exceeds the exact integer range of the simulator")
        return cls(label, tuple(tuple(map(tuple, group)) for group in groups), capacity)

    def score(self, choices: list[int]) -> tuple[int, int]:
        if len(choices) != len(self.groups) or any(
            type(choice) is not int or not 0 <= choice < len(group)
            for group, choice in zip(self.groups, choices, strict=True)
        ):
            raise ValueError(f"{self.id}: expected one original option index per group")
        selected = [group[choice] for group, choice in zip(self.groups, choices, strict=True)]
        return sum(weight for weight, _ in selected), sum(value for _, value in selected)


def classical_result(problem: MCKP, row: dict) -> dict:
    weight, value = problem.score(row["selection"])
    if weight > problem.capacity:
        raise ValueError(f"{problem.id}: {row['method']} returned an overweight assignment")
    return {**row, "solver_type": "classical", "best_cost": weight, "best_value": value,
            "best_choices": row["selection"]}


def benchmark(problem: MCKP, args: argparse.Namespace) -> list[dict]:
    reference = classical_result(problem, solve_cp_sat(problem))
    optimum = reference["best_value"]
    problem = replace(problem, optimal_value=optimum)
    classical = [classical_result(problem, row) for row in run_classical(problem, seed=args.hld_seed)]
    for row in classical:
        if row["method"] in {"highs", "pawlewicz"} and row["best_value"] != optimum:
            raise ValueError(f"{problem.id}: {row['method']} differs from CP-SAT")
    samplers = run_quantum(problem, grid=args.grid, sampling_seed=args.sampling_seed, attempts=args.attempts)
    for row in samplers:
        row["solver_type"] = "analytic_reference" if row["depth"] == 0 else "quantum_simulation"
        if row["best_choices"] is not None:
            weight, value = problem.score(row["best_choices"])
            if weight != row["best_cost"] or value != row["best_value"] or weight > problem.capacity:
                raise ValueError(f"{problem.id}: decoded {row['method']} sample disagrees with MCKP")
        if (row["optimal_count"] > 0) != (row["best_value"] == optimum):
            raise ValueError(f"{problem.id}: inconsistent {row['method']} optimal sample count")

    results = [reference, *classical, *samplers]
    for row in results:
        value = row["best_value"]
        if value is not None and value > optimum:
            raise ValueError(f"{problem.id}: {row['method']} exceeded the CP-SAT bound")
        row.update(
            instance_id=problem.id, group_count=len(problem.groups),
            total_options=sum(map(len, problem.groups)), capacity=problem.capacity,
            optimal_value=optimum, reached_optimum=value == optimum,
            best_gap_pct=(100 * (optimum - value) / optimum if optimum else 0.0)
            if value is not None else None,
        )
    return results


def aggregate(rows: list[dict]) -> list[dict]:
    buckets = defaultdict(list)
    for row in rows:
        for size in ("all", row["group_count"]):
            buckets[size, row["method"]].append(row)
    output = []
    metrics = {
        "p_feasible": mean, "p_opt_per_attempt": mean,
        "p_opt_per_attempt_median": median, "best_gap_pct": mean,
        "solve_seconds_median": median,
    }
    for (size, method), group in buckets.items():
        cells = {}
        for metric, summarize in metrics.items():
            source = metric.removesuffix("_median")
            values = [row[source] for row in group if row.get(source) is not None]
            cells[metric] = summarize(values) if values else None
        output.append(dict(group_count=size, method=method, instances=len(group),
                           instances_with_optimum=sum(row["reached_optimum"] for row in group), **cells))
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grid", type=int, default=24, help="angle grid points per axis")
    parser.add_argument("--attempts", type=int, default=1024)
    parser.add_argument("--sampling-seed", type=int, default=2026)
    parser.add_argument("--hld-seed", type=int, default=0)
    args = parser.parse_args()
    if args.grid < 2 or args.attempts < 1 or min(args.sampling_seed, args.hld_seed) < 0:
        parser.error("use grid >= 2, positive attempts and nonnegative seeds")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")
    raw = json.loads(args.instances.read_text(encoding="utf-8"))
    instances = raw if isinstance(raw, list) else [raw]
    problems = [MCKP.read(item) for item in instances]
    if not problems or len({problem.id for problem in problems}) != len(problems):
        parser.error("supply at least one instance and use unique ids")
    rows = [row for problem in problems for row in benchmark(problem, args)]
    summary = aggregate(rows)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / "results.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    report = {
        "problem": "mandatory_multiple_choice_knapsack",
        "protocol": {
            "grid_per_axis": args.grid, "attempts": args.attempts,
            "sampling_seed": args.sampling_seed, "hld_seed": args.hld_seed,
        },
        "instances": instances, "results": rows, "summary": summary,
    }
    (args.output_dir / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{len(problems)} instances, {len(rows)} rows in {args.output_dir}")


if __name__ == "__main__":
    main()
