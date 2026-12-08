"""Compare the released solvers on a new native Selective-MCKP panel."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from time import perf_counter

from ..knapsack_benchmark.krajniak import UPSTREAM_CODE


RELEASE = "v1.1.2"
COMMIT = "c1764180c027f7e24ae8b134c01b96b15bc291df"
SOURCE = f"https://github.com/jkrajniak/knapsack-hld/tree/{RELEASE}"
CORRELATIONS = ("uncorrelated", "weakly", "strongly", "inversely_strongly")
SOLVERS = ("highs", "hld", "partition_optimal")
SOLVER_SEED = 7
WALL_TIME_GRACE_SECONDS = 4.0


def finite_number(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def load_upstream() -> None:
    if str(UPSTREAM_CODE) not in sys.path:
        sys.path.insert(0, str(UPSTREAM_CODE))


def solve(instance_data: dict, name: str, tuned: dict, limit: float, connection) -> None:
    load_upstream()
    from heuristics.partition_optimal import PartitionOptimalAdapter
    from instances.schema import InstanceModel
    from solvers.base import SolverStatus, validate_solution
    from solvers.highs import HighsAdapter
    from solvers.hld import HldAdapter

    instance = InstanceModel.model_validate(instance_data)
    if name == "highs":
        solver = HighsAdapter(threads=1, mip_rel_gap=0)
    elif name == "hld":
        solver = HldAdapter(
            k=tuned["k"], n_iter=tuned["n_iter"], alpha=tuned["alpha"],
            lambda_max_override=tuned["lambda_max"], sub_solver_threads=1,
        )
    else:
        solver = PartitionOptimalAdapter(k=8, sub_solver_threads=1)
    started = perf_counter()
    result = solver.solve(instance, time_limit_s=limit, random_seed=SOLVER_SEED)
    row = empty_result(
        str(result.status), perf_counter() - started, solver_seconds=result.wall_time_s,
    )
    if result.status in (SolverStatus.OPTIMAL, SolverStatus.FEASIBLE, SolverStatus.TIMEOUT):
        try:
            validate_solution(instance, result)
        except ValueError as error:
            row["validation_error"] = str(error)
        else:
            row.update(
                feasible=True, profit=result.profit, cost=result.total_cost,
                selected={str(i): j for i, j in result.items_selected.items() if j is not None},
                mip_gap=finite_number(result.solver_metadata.get("mip_gap")),
                dual_bound=finite_number(result.solver_metadata.get("mip_dual_bound")),
            )
    with connection:
        connection.send(row)


def empty_result(status: str, elapsed: float, *, solver_seconds=None, watchdog=False) -> dict:
    return {
        "status": status, "elapsed_seconds": elapsed, "solver_seconds": solver_seconds,
        "watchdog": watchdog, "feasible": False, "profit": None, "cost": None,
        "mip_gap": None, "dual_bound": None, "selected": None, "validation_error": None,
    }


def bounded_solve(instance: dict, name: str, tuned: dict, limit: float) -> dict:
    context = get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    started = perf_counter()
    process = context.Process(target=solve, args=(instance, name, tuned, limit, sender))
    with receiver, sender:
        process.start()
        sender.close()
        try:
            if receiver.poll(limit + WALL_TIME_GRACE_SECONDS):
                return receiver.recv()
            return empty_result("timeout", perf_counter() - started, watchdog=True)
        except EOFError:
            return empty_result("error", perf_counter() - started)
        finally:
            process.join(timeout=0.5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()


def run_case(parameters: dict, tuned: dict, limit: float) -> tuple[dict, list[dict]]:
    load_upstream()
    from instances.generator import generate_instance

    instance = generate_instance(**parameters)
    case_id = (
        f"hld-native-N{instance.N}-M{instance.M}-{instance.correlation}"
        f"-f{instance.f:g}-s{instance.seed}"
    )
    instance_data = instance.model_dump(mode="json")
    rows = [
        {
            "instance_id": case_id, **parameters, "Budget": instance.B,
            "solver": name, **bounded_solve(instance_data, name, tuned, limit),
        }
        for name in SOLVERS
    ]
    annotate_comparisons(rows)
    return {"instance_id": case_id, **instance_data, "R": parameters["R"]}, rows


def annotate_comparisons(rows: list[dict]) -> None:
    highs, _, equal_split = rows
    incumbent = highs["profit"]
    optimum = incumbent if highs["status"] == "optimal" and highs["feasible"] else None
    upper_bound = highs["dual_bound"]
    maximum = max((row["profit"] for row in rows if row["feasible"]), default=0)
    if optimum is not None and maximum > optimum:
        raise RuntimeError(f"A feasible objective exceeds certified optimum on {highs['instance_id']}")
    if upper_bound is not None and upper_bound + 1e-6 < maximum:
        raise RuntimeError(f"A feasible objective exceeds the MILP upper bound on {highs['instance_id']}")
    for row in rows:
        profit = row["profit"]
        row.update(
            certified_optimum=optimum,
            highs_validated_value=incumbent,
            optimum_gap_pct=(100 * (optimum - profit) / optimum if profit is not None and optimum else None),
            gap_upper_pct=(
                100 * max(0.0, upper_bound - profit) / upper_bound
                if profit is not None and upper_bound and upper_bound > 0 else None
            ),
            profit_delta_vs_highs_pct=(
                100 * (profit - incumbent) / incumbent if profit is not None and incumbent else None
            ),
            profit_gain_vs_partition_pct=(
                100 * (profit - equal_split["profit"]) / equal_split["profit"]
                if profit is not None and equal_split["profit"] else None
            ),
        )


def write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], sizes: list[int]) -> list[dict]:
    summary = []
    for size in sizes:
        for solver in SOLVERS:
            cases = [row for row in rows if row["N"] == size and row["solver"] == solver]
            gaps = [row["optimum_gap_pct"] for row in cases if row["optimum_gap_pct"] is not None]
            gains = [
                row["profit_gain_vs_partition_pct"]
                for row in cases if row["profit_gain_vs_partition_pct"] is not None
            ]
            summary.append({
                "N": size, "solver": solver, "cases": len(cases),
                "validated_feasible": sum(row["feasible"] for row in cases),
                "solver_optimal": sum(row["status"] == "optimal" and row["feasible"] for row in cases),
                "timeouts": sum(row["status"] == "timeout" for row in cases),
                "certified_reference_cases": len(gaps),
                "optimum_matches": sum(gap == 0 for gap in gaps),
                "median_optimum_gap_pct": median(gaps) if gaps else None,
                "median_gain_vs_partition_pct": median(gains) if gains else None,
                "wins_vs_partition": sum(gain > 0 for gain in gains),
                "gain_vs_partition_cases": len(gains),
                "median_elapsed_seconds": median(row["elapsed_seconds"] for row in cases),
            })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    parser.add_argument("--time-limit", type=float, default=15.0)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.output_dir.exists() or args.output_dir.is_symlink():
        parser.error("choose a new output directory")
    if (
        min(args.sizes) < 8 or min(args.seeds) < 0
        or args.jobs < 1 or not math.isfinite(args.time_limit) or args.time_limit <= 0
    ):
        parser.error("use sizes >= 8, nonnegative seeds, and a positive time limit and worker count")
    sizes, seeds = sorted(set(args.sizes)), sorted(set(args.seeds))
    tuned = json.loads((UPSTREAM_CODE.parent / "configs/hld_smac_best.json").read_text())
    parameters = [
        {"N": n, "M": 5, "correlation": kind, "f": 0.5, "seed": seed, "R": 1000}
        for n, kind, seed in product(sizes, CORRELATIONS, seeds)
    ]
    instances, results = [], []
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        for instance, rows in pool.map(
            run_case, parameters, [tuned] * len(parameters), [args.time_limit] * len(parameters),
        ):
            instances.append(instance)
            results.extend(rows)
            statuses = ", ".join(
                f"{row['solver']}={row['status']}{' (wall limit)' if row['watchdog'] else ''}"
                for row in rows
            )
            print(f"{instance['instance_id']} {statuses}", flush=True)
    protocol = {
        "problem": "selective_mckp",
        "source": SOURCE, "upstream_release": RELEASE, "upstream_commit": COMMIT,
        "item_order": ["profit", "cost"], "generator": parameters,
        "software": {"python": platform.python_version(), "numpy": version("numpy"), "highspy": version("highspy")},
        "time_limit_seconds": args.time_limit, "wall_time_grace_seconds": WALL_TIME_GRACE_SECONDS,
        "concurrent_instance_workers": args.jobs,
        "solver_seed": SOLVER_SEED, "native_threads": 1,
        "highs_mip_rel_gap": 0, "partition_optimal_k": 8, "hld_calibration": tuned,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".hld-scale-", dir=args.output_dir.parent) as tmp:
        directory = Path(tmp)
        (directory / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        with gzip.open(directory / "instances.json.gz", "wt", encoding="utf-8") as file:
            json.dump(instances, file, separators=(",", ":"), allow_nan=False)
        with gzip.open(directory / "solutions.json.gz", "wt", encoding="utf-8") as file:
            json.dump(
                [{key: row[key] for key in ("instance_id", "solver", "selected")} for row in results],
                file, separators=(",", ":"), allow_nan=False,
            )
        write_table(directory / "results.csv", [{k: v for k, v in row.items() if k != "selected"} for row in results])
        write_table(directory / "summary.csv", summarize(results, sizes))
        directory.rename(args.output_dir)


if __name__ == "__main__":
    main()
