"""Generate paired small instances from the native Krajniak SMCKP generator."""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

from ..knapsack_benchmark.krajniak import UPSTREAM_CODE

GROUP_COUNTS = (3, 5, 7)
REAL_OPTIONS = 3
CORRELATIONS = {
    "u": "uncorrelated",
    "w": "weakly",
    "s": "strongly",
    "i": "inversely_strongly",
}
BUDGET_PERCENTAGES = (25, 75)
SEEDS = range(2026, 2029)
AMPLITUDE = 1000
SOURCE = "https://github.com/jkrajniak/knapsack-hld/blob/v1.1.2/code/instances/generator.py"
COMMIT = "c1764180c027f7e24ae8b134c01b96b15bc291df"


def generate_cases() -> dict[str, list[dict]]:
    if not UPSTREAM_CODE.is_dir():
        raise RuntimeError("Set up the Krajniak checkout with bash implement/Krajniak/setup.sh")
    sys.path.insert(0, str(UPSTREAM_CODE))
    try:
        from instances.generator import generate_instance
    finally:
        sys.path.pop(0)

    panels = {"mandatory": [], "selective": []}
    for groups, tag, percentage, seed in product(GROUP_COUNTS, CORRELATIONS, BUDGET_PERCENTAGES, SEEDS):
        generated = generate_instance(
            N=groups, M=REAL_OPTIONS, correlation=CORRELATIONS[tag],
            f=percentage / 100, seed=seed, R=AMPLITUDE,
        )
        options = [[[weight, profit] for profit, weight in group] for group in generated.items]
        min_cost = sum(min(weight for weight, _ in group) for group in options)
        best_cost = sum(min(group, key=lambda option: (-option[1], option[0]))[0] for group in options)
        # Anchor within the feasible mandatory range while keeping all real
        # choices. The native selective budget is unchanged in its own panel.
        mandatory_budget = min_cost + percentage * (best_cost - min_cost) // 100
        pair_id = f"hld-{groups}x{REAL_OPTIONS}-{tag}-f{percentage}-s{seed}"
        generator = {
            "name": "Krajniak Selective-MCKP generator",
            "source": SOURCE, "commit": COMMIT,
            "groups": groups, "real_options_per_group": REAL_OPTIONS,
            "correlation": CORRELATIONS[tag], "f": percentage / 100, "seed": seed,
            "R": AMPLITUDE,
            "native_selective_budget": generated.B,
            "mandatory_min_cost": min_cost,
            "mandatory_max_profit_cost": best_cost,
        }
        panels["mandatory"].append({
            "id": f"{pair_id}-mckp", "pair_id": pair_id, "decision_model": "mandatory_mckp",
            "groups": options, "capacity": mandatory_budget, "generator": generator,
        })
        panels["selective"].append({
            "id": f"{pair_id}-smckp", "pair_id": pair_id, "decision_model": "selective_mckp",
            "groups": [[[0, 0], *group] for group in options],
            "capacity": generated.B, "generator": generator,
        })
    return panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    panels = generate_cases()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for model, cases in panels.items():
        path = args.output_dir / f"{model}-instances.json"
        path.write_text(json.dumps(cases, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"{model}: {len(cases)} instances")


if __name__ == "__main__":
    main()
