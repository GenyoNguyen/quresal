"""Run Selective-MCKP with noisy local FakeKingston QAOA."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from quresal._baseline_types import validate_data  # noqa: E402
from quresal._cli_qaoa import (  # noqa: E402
    add_qaoa_arguments,
    print_qaoa,
    qaoa_config,
    qaoa_defaults_description,
)
from quresal.baselines import BaselineConfig, solve_baseline  # noqa: E402
from quresal.selective_mckp import load_selective_mckp_data  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            qaoa_defaults_description()
            + "Automatic sufficient penalty; no repair or optimality guarantee. "
            "Cooperative timeouts may overrun in-flight stages."
        ),
    )
    parser.add_argument(
        "dataset", type=Path, help="Path to a saved Selective-MCKP JSON dataset."
    )
    add_qaoa_arguments(parser)
    parser.add_argument(
        "--solver-seed",
        type=int,
        default=7,
        help=(
            "Quantum randomness seed in [0,2147483646], distinct from "
            "dataset generation seed."
        ),
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help=(
            "Positive seconds for all method stages; default 300, "
            "cooperative deadline; cap 20 active qubits."
        ),
    )
    args = parser.parse_args(argv)
    try:
        config = BaselineConfig(
            qaoa=qaoa_config(args),
            solver_seed=args.solver_seed,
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
        result = solve_baseline(data, "qaoa", config=config)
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
    print(f"Dataset: {dataset}")
    print(f"Groups: {data.N}")
    print(f"Original options per group: {data.M}")
    print(f"Budget: {data.B}")
    print_qaoa(result.to_dict(), data.B, data)


if __name__ == "__main__":
    raise SystemExit(main())
