"""Convert and exhaustively score the authors' three-person incentive example."""

from __future__ import annotations

import argparse
import csv
import json
import math
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path


REVISION = "3098805039477f5241f24e71cfaea694236fcbfe"
REPOSITORY = "https://github.com/LucasJavaudin/individualized-incentives-algorithm"
SAMPLE_SHA256 = "2b0ebb7b366ab1507cdd55a02a8e4d72502dd1fba18550a92ff6bc315d364f05"
ALGORITHM_SHA256 = "a6fc2d0eefa8a14aabfe4f90d6a0159dabeda8aade71d92a29859f7c91f83a13"
AUTHOR_BUDGET = 10000


def read_sample(data: bytes) -> list[list[tuple[int, int]]]:
    lines = [line.strip() for line in data.decode("utf-8").splitlines()]
    rows = [tuple(map(int, line.split(","))) for line in lines if line and not line.startswith("#")]
    if len(rows) != 6 or any(len(row) != 4 for row in rows):
        raise ValueError("The author's sample must have three groups of four alternatives")
    return [list(zip(utilities, energy, strict=True))
            for utilities, energy in zip(rows[::2], rows[1::2], strict=True)]


def to_mckp(raw_groups: list[list[tuple[int, int]]]) -> list[list[list[int]]]:
    groups = []
    for group in raw_groups:
        default_utility, default_energy = max(group, key=lambda pair: (pair[0], -pair[1]))
        options = [[default_utility - utility, default_energy - energy] for utility, energy in group]
        if any(weight < 0 or value < 0 for weight, value in options):
            raise ValueError("The native sample cannot be used as nonnegative [weight, value] pairs")
        groups.append(options)
    return groups


def score(groups, choices) -> tuple[int, int]:
    picked = [group[j] for group, j in zip(groups, choices, strict=True)]
    return sum(weight for weight, _ in picked), sum(value for _, value in picked)


def enumerate_frontier(groups, budgets) -> list[dict]:
    assignments = [
        (choices, *score(groups, choices))
        for choices in product(*(range(len(group)) for group in groups))
    ]
    rows = []
    for budget in budgets:
        feasible = [assignment for assignment in assignments if assignment[1] <= budget]
        optimum = max(value for _, _, value in feasible)
        ties = [choices for choices, _, value in feasible if value == optimum]
        rows.append({
            "capacity": budget, "feasible_count": len(feasible), "optimal_value": optimum,
            "optimum_count": len(ties), "optimum_choices": ties,
        })
    return rows


def run_upstream(path, sample, raw_groups, groups, frontier) -> list[dict]:
    if sha256(path.read_bytes()).hexdigest() != ALGORITHM_SHA256:
        raise ValueError("Expected algorithm.py at the pinned upstream revision")
    spec = spec_from_file_location("javaudin_upstream", path)
    upstream = module_from_spec(spec)
    spec.loader.exec_module(upstream)
    rows = []
    for method, remove_lp_dominated in (("readme_greedy", False), ("lp_extremes_greedy", True)):
        data = upstream.Data()
        data.read(sample, verbose=False)
        if remove_lp_dominated:
            data.remove_efficiency_dominated(verbose=False)
        for exact in frontier:
            budget = exact["capacity"]
            result = data.run_algorithm(budget=budget, verbose=False)
            choices = [
                original.index(tuple(data.list[i][j]))
                for i, (original, j) in enumerate(zip(raw_groups, result.optimal_state, strict=True))
            ]
            cost, value = score(groups, choices)
            if (not math.isclose(cost, result.expenses, abs_tol=1e-10)
                    or not math.isclose(value, result.total_energy_gains, abs_tol=1e-10)
                    or cost > budget or value > exact["optimal_value"]):
                raise ValueError(f"Original policy does not match decoded choices for Q={budget}")
            rows.append({
                "method": method, "capacity": budget, "choices": choices, "cost": cost,
                "value": value, "optimal_value": exact["optimal_value"],
                "gap": exact["optimal_value"] - value,
            })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({
            field: json.dumps(value) if isinstance(value, list) else value
            for field, value in row.items()
        } for row in rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--upstream-algorithm", type=Path)
    args = parser.parse_args()
    sample = args.sample.read_bytes()
    if sha256(sample).hexdigest() != SAMPLE_SHA256:
        parser.error("expected python/sample_data.txt at the pinned upstream revision")
    raw_groups = read_sample(sample)
    groups = to_mckp(raw_groups)
    saturation_budget = sum(max(option[0] for option in group) for group in groups)
    budgets = [*range(1, saturation_budget), AUTHOR_BUDGET]
    frontier = enumerate_frontier(groups, [*range(saturation_budget + 1), AUTHOR_BUDGET])
    cases = [{
        "id": f"javaudin-transport-subsidy-q{budget}", "capacity": budget, "groups": groups,
        "budget_origin": "upstream_readme_example" if budget == AUTHOR_BUDGET else "benchmark_sweep",
    } for budget in budgets]
    greedy = run_upstream(args.upstream_algorithm, args.sample, raw_groups, groups, frontier) if args.upstream_algorithm else []
    source = {
        "publication_doi": "10.1080/23249935.2023.2284353",
        "model": "Section 3.3, equations (8) and (9)",
        "source_revision": REVISION,
        "sample_url": f"{REPOSITORY}/blob/{REVISION}/python/sample_data.txt",
        "sample_sha256": SAMPLE_SHA256,
        "algorithm_url": f"{REPOSITORY}/blob/{REVISION}/python/algorithm.py",
        "algorithm_sha256": ALGORITHM_SHA256,
        "readme_url": f"{REPOSITORY}/blob/{REVISION}/README.md#command-run_from_file",
        "license_url": f"{REPOSITORY}/blob/{REVISION}/LICENSE",
        "original_column_order": ["intrinsic_utility", "energy_indicator"],
        "budget_default": "unlimited", "readme_example_budget": AUTHOR_BUDGET,
        "first_budget_where_all_combinations_are_feasible": saturation_budget,
        "benchmark_tight_budgets": budgets[:-1],
        "coefficient_conversion": "w = default utility minus option utility; p = default energy indicator minus option indicator",
        "quantization": "none",
        "choice_index_base": 0,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "sample_data.txt").write_bytes(sample)
    for name, data in (("instances.json", cases), ("source.json", source)):
        (args.output_dir / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "frontier.csv", frontier)
    if greedy:
        write_csv(args.output_dir / "javaudin_greedy.csv", greedy)


if __name__ == "__main__":
    main()
