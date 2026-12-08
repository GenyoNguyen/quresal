"""Generate mandatory multiple-choice knapsack instances for the benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path


SOURCE = Path(__file__).resolve().parents[1] / "Krajniak" / ".upstream" / "code"
GROUP_COUNTS = (3, 5, 7)
TYPE_IDS = (1, 2, 3)
SEEDS = range(2026, 2032)
ITEMS_PER_GROUP = 3
COEFFICIENT_RANGE = 25


def generate_cases() -> list[dict]:
    if not SOURCE.is_dir():
        raise RuntimeError("Set up the Krajniak checkout with bash implement/Krajniak/setup.sh")
    sys.path.insert(0, str(SOURCE))
    try:
        from instances.pisinger_generator import generate_pisinger_instance
    finally:
        sys.path.pop(0)

    cases = []
    for count, type_id, seed in product(GROUP_COUNTS, TYPE_IDS, SEEDS):
        parameters = {
            "n_classes": count,
            "n_items": ITEMS_PER_GROUP,
            "r": COEFFICIENT_RANGE,
            "type_id": type_id,
            "seed": seed,
        }
        instance = generate_pisinger_instance(**parameters)
        # The upstream generator stores (profit, cost), while the benchmark
        # schema stores (weight, value).
        groups = [
            [[weight, value] for value, weight in group]
            for group in instance.items
        ]
        case_id = f"pisinger-{count}x{ITEMS_PER_GROUP}-t{type_id}-s{seed}"
        if any(weight <= 0 or value <= 0 for group in groups for weight, value in group):
            raise RuntimeError(f"{case_id} contains a nonpositive option")
        if sum(min(weight for weight, _ in group) for group in groups) > instance.B:
            raise RuntimeError(f"{case_id} is infeasible")
        cases.append({
            "id": case_id,
            "groups": groups,
            "capacity": instance.B,
            "generator": {
                "name": "Pisinger 1995 MCKP",
                "source": "https://doi.org/10.1016/0377-2217(95)00015-I",
                "port": "https://github.com/jkrajniak/knapsack-hld/tree/v1.1.2",
                "correlation": instance.correlation.value,
                **parameters,
            },
        })
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = generate_cases()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(cases, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
