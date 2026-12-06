"""Run classical Selective-MCKP baselines and optionally save a JSON report."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from quresal._baseline_types import validate_data  # noqa: E402
from quresal.baselines import (  # noqa: E402
    BaselineConfig,
    _summarize,
    compare_baselines,
    solve_baseline,
)
from quresal.selective_mckp import load_selective_mckp_data  # noqa: E402


class OutputConflict(ValueError):
    pass


def _check_output(output, dataset, overwrite):
    if output is None:
        return
    for protected in (dataset, dataset.with_suffix(".provenance.json")):
        if output.resolve() == protected.resolve() or (
            output.exists() and protected.exists() and output.samefile(protected)
        ):
            raise OutputConflict("output must not alias the dataset or provenance")
    if os.path.lexists(output) and not overwrite:
        raise OutputConflict(f"output exists: {output}; use --overwrite")
    if output.is_dir():
        raise OutputConflict(f"output is a directory: {output}")


def _publish(output, content, overwrite, dataset):
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=".quresal-baseline-", delete=False
        ) as handle:
            staged = Path(handle.name)
            handle.write(content.encode("utf-8"))
        _check_output(output, dataset, overwrite)
        if overwrite:
            os.replace(staged, output)
        else:
            # Same-directory hard link publishes the completed bytes exclusively.
            try:
                os.link(staged, output)
            except FileExistsError as exc:
                raise OutputConflict(
                    f"output appeared during publication: {output}"
                ) from exc
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def _text(report):
    print(f"Dataset: {report['dataset']['path']}")
    print("Method              status      profit  cost/budget  gap (%)  seconds")
    for result in report["results"]:
        metric = report["metrics"][result["method"]]
        gap = metric["gap_percent"]
        gap_label = f"{gap:.4f}" if gap is not None else "unavailable"
        kind = (
            "exact reference"
            if result["proven_optimal"]
            else "uncertified"
            if result["method"] == "highs"
            else "heuristic"
        )
        profit = result["profit"] if result["profit"] is not None else "unavailable"
        cost = (
            result["total_cost"] if result["total_cost"] is not None else "unavailable"
        )
        print(
            f"{result['method']:19} {result['status']:11} {profit}  "
            f"{cost}/{report['dataset']['B']}  {gap_label}  "
            f"{result['wall_time_s']:.6f} ({kind}; {result['solution_source']})"
        )
        print(f"  Choices (0=skip): {result['choices']}")
        if result["method"] == "qubo":
            raw = result["metadata"]["qubo"]
            print(f"  Backend: {raw['backend']}; feasible: {result['feasible']}")
            print(
                f"  Penalty: {raw['penalty']}; reads: {raw['reads']}; "
                f"sweeps: {raw['sweeps']}; seed: {raw['seed']}; "
                f"completed sweeps: {raw['sweeps_completed']}"
            )
            print(
                f"  Allocation/QUBO variables: {raw['allocation_variables']}/"
                f"{raw['qubo_variables']}; energy: {raw['energy']}"
            )
            if raw["raw_bits"] is not None:
                print(f"  Raw selected options: {raw['selected_options_by_group']}")
                print(f"  Raw selected profit: {raw['raw_profit']}")
                print(
                    f"  Raw selected cost: {raw['raw_total_cost']}/"
                    f"{report['dataset']['B']}"
                )
                if not result["feasible"]:
                    print("  INFEASIBLE: raw totals do not describe a valid allocation")
            else:
                print("  No annealing candidate available")
    print("Settings: " + json.dumps(report["config"], sort_keys=True))
    print(
        "HLD versus partition: "
        + json.dumps(report["hld_vs_partition"], sort_keys=True)
    )


def main(argv=None):
    started = time.perf_counter()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "QUBO uses classical simulated annealing with fixed penalty 20.0; "
            "no repair or optimality guarantee."
        ),
    )
    parser.add_argument(
        "dataset", type=Path, help="Path to a saved Selective-MCKP JSON dataset."
    )
    parser.add_argument(
        "--method",
        choices=("compare", "highs", "partition_optimal", "hld", "qubo"),
        default="compare",
        help="Run all four methods or one method; qubo uses simulated annealing.",
    )
    parser.add_argument(
        "--partitions",
        type=int,
        default=2,
        help=(
            "Positive partition count for HLD/partition-optimal; capped at group count."
        ),
    )
    parser.add_argument(
        "--hld-iterations",
        type=int,
        default=20,
        help="Positive number of HLD resource-price bisection iterations.",
    )
    parser.add_argument(
        "--hld-alpha",
        type=float,
        default=0.9,
        help=(
            "HLD budget-mixing weight in [0,1]; 0 uses equal shares, 1 "
            "estimated demand."
        ),
    )
    parser.add_argument(
        "--hld-lambda-max",
        type=float,
        help=(
            "Positive HLD price upper bound; omitted uses the derived "
            "profit/cost bound."
        ),
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=60,
        help=(
            "Positive seconds per method, including all solve stages; "
            "cooperative deadline, may overrun in-flight work."
        ),
    )
    parser.add_argument(
        "--solver-seed",
        type=int,
        default=7,
        help=(
            "Solver/annealing randomness seed in [0,2147483646]; distinct from "
            "dataset generation seed."
        ),
    )
    parser.add_argument(
        "--batch-jobs",
        type=int,
        default=1,
        help=(
            "Positive parallel MILP batch workers for HLD/partition-optimal; "
            "capped at effective partitions; native threads remain 1."
        ),
    )
    parser.add_argument(
        "--qubo-reads",
        type=int,
        default=256,
        help="Positive number of independent annealing reads for QUBO.",
    )
    parser.add_argument(
        "--qubo-sweeps",
        type=int,
        default=2000,
        help=(
            "QUBO annealing steps: one proposed bit flip per read per sweep; "
            "nonnegative, 0 evaluates initial states only."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the JSON report on stdout instead of human-readable text.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Save JSON to this path, relative to launch directory; "
            "input/provenance paths are protected."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace an existing report; requires --output and cannot replace "
            "dataset/provenance."
        ),
    )
    args = parser.parse_args(argv)
    try:
        if args.overwrite and args.output is None:
            raise ValueError("--overwrite requires --output")
        config = BaselineConfig(
            partitions=args.partitions,
            hld_iterations=args.hld_iterations,
            hld_alpha=args.hld_alpha,
            hld_lambda_max=args.hld_lambda_max,
            time_limit_s=args.time_limit,
            solver_seed=args.solver_seed,
            batch_jobs=args.batch_jobs,
            qubo_reads=args.qubo_reads,
            qubo_sweeps=args.qubo_sweeps,
        )
        _check_output(args.output, args.dataset, args.overwrite)
        loading = time.perf_counter()
        data = load_selective_mckp_data(args.dataset)
        validate_data(data)
        dataset_bytes = args.dataset.read_bytes()
        load_s = time.perf_counter() - loading
    except (ValueError, UnicodeError) as exc:
        print(
            f"{parser.format_usage().rstrip()}\n{parser.prog}: error: {exc}",
            file=sys.stderr,
        )
        return 2
    except OSError as exc:
        print(f"baseline input/output error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.method == "compare":
            comparison = compare_baselines(data, config=config)
        else:
            comparison = _summarize(
                data, config, [solve_baseline(data, args.method, config=config)]
            )
        preparation = time.perf_counter()
        report = dict(
            schema_version=2,
            dataset=dict(
                path=str(args.dataset.resolve()),
                sha256=hashlib.sha256(dataset_bytes).hexdigest(),
                N=data.N,
                M=data.M,
                B=data.B,
                correlation=data.correlation,
                f=data.f,
                seed=data.seed,
                generator_version=data.generator_version,
            ),
            **comparison.to_dict(),
        )
        report["timings"] = dict(
            load_s=load_s,
            report_s=time.perf_counter() - preparation,
            end_to_end_s=time.perf_counter() - started,
        )
        content = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output is not None:
            _publish(args.output, content, args.overwrite, args.dataset)
        if args.json:
            print(content, end="")
        else:
            _text(report)
        failed = any(result.status == "error" for result in comparison.results)
        if failed:
            print(
                "one or more baseline methods failed; see result diagnostics",
                file=sys.stderr,
            )
        return 1 if failed else 0
    except OutputConflict as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"baseline execution/report error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
