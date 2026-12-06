"""Run a Selective-MCKP dataset with fixed-penalty QUBO simulated annealing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from quresal._baseline_types import validate_data  # noqa: E402
from quresal.baselines import BaselineConfig, solve_baseline  # noqa: E402
from quresal.selective_mckp import load_selective_mckp_data  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Penalty is fixed at 20.0. Infeasible samples are reported without "
            "repair; timeouts may overrun in-flight stages."
        ),
    )
    parser.add_argument(
        "dataset", type=Path, help="Path to a saved Selective-MCKP JSON dataset."
    )
    parser.add_argument(
        "--reads",
        type=int,
        default=256,
        help="Positive number of independent annealing reads.",
    )
    parser.add_argument(
        "--sweeps",
        type=int,
        default=2000,
        help=(
            "Nonnegative annealing steps, one proposed bit flip per read; 0 "
            "evaluates initial states only."
        ),
    )
    parser.add_argument(
        "--solver-seed",
        type=int,
        default=7,
        help=(
            "Annealing randomness seed in [0,2147483646], distinct from "
            "dataset generation seed."
        ),
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=60,
        help="Positive seconds for all method stages; cooperative deadline.",
    )
    args = parser.parse_args(argv)
    try:
        config = BaselineConfig(
            qubo_reads=args.reads,
            qubo_sweeps=args.sweeps,
            solver_seed=args.solver_seed,
            time_limit_s=args.time_limit,
        )
        data = load_selective_mckp_data(args.dataset)
        validate_data(data)
    except (ValueError, UnicodeError) as exc:
        print(
            f"{parser.format_usage().rstrip()}\n{parser.prog}: error: {exc}",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"allocation input/output error: {exc}", file=sys.stderr)
        return 1
    try:
        result = solve_baseline(data, "qubo", config=config)
        _report(args.dataset, data, result)
        if result.status == "error":
            print(
                f"allocation execution error: {result.metadata['error']}",
                file=sys.stderr,
            )
            return 1
        return 0
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"allocation execution/report error: {exc}", file=sys.stderr)
        return 1


def _report(dataset, data, result):
    raw = result.metadata["qubo"]
    print(f"Dataset: {dataset}")
    print("Method: simulated annealing")
    print(f"Status: {result.status}")
    print(f"Groups: {data.N}")
    print(f"Original options per group: {data.M}")
    print(f"Budget: {data.B}")
    print(f"Allocation variables: {raw['allocation_variables']}")
    print(f"QUBO variables: {raw['qubo_variables']}")
    print(f"Penalty: {raw['penalty']}")
    print(f"Reads: {raw['reads']}; sweeps: {raw['sweeps']}; seed: {raw['seed']}")
    print(f"Completed sweeps: {raw['sweeps_completed']}")
    print(f"Method wall time: {result.wall_time_s:.6f} seconds")
    print(f"Stage timings: {result.metadata['timings']}")
    print(f"QUBO energy: {raw['energy']}")
    print(f"Feasible allocation: {result.feasible}")
    if raw["raw_bits"] is None:
        print("No annealing candidate available")
        return
    print("\nAllocation")
    for i, selected in enumerate(raw["selected_options_by_group"]):
        options = ((0, 0),) + data.items[i]
        profit = sum(options[j][0] for j in selected)
        cost = sum(options[j][1] for j in selected)
        status = ""
        if i in raw["invalid_groups"]:
            status = "; INVALID: expected exactly one choice"
        elif selected == [0]:
            status = "; skipped"
        print(f"  Group {i}: selected {selected}; cost={cost}; profit={profit}{status}")
        for j in selected:
            option_profit, option_cost = options[j]
            print(
                f"    Group {i} option {j}: profit={option_profit}; cost={option_cost}"
            )
    print(f"\nRaw selected cost: {raw['raw_total_cost']}/{data.B}")
    print(f"Raw selected profit: {raw['raw_profit']}")
    if not result.feasible:
        print("INFEASIBLE: raw totals do not describe a valid allocation")


if __name__ == "__main__":
    raise SystemExit(main())
