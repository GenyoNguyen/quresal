"""Run the author's Selective-MCKP solvers and score the original constraints."""

import argparse
import csv
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

from heuristics.partition_optimal import PartitionOptimalAdapter
from instances.generator import generate_instance
from instances.io import instance_id
from instances.schema import InstanceModel
from solvers import InvalidSolutionError, SolverStatus, validate_solution
from solvers.guarded_hld import GuardedHldAdapter
from solvers.highs import HighsAdapter
from solvers.hld import HldAdapter


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / ".zenodo-data.tar.gz"
MANIFEST = "knapsack-hld-dataset-v1.2/instances/MANIFEST.json"
CONFIG = ROOT / ".upstream/configs/hld_smac_best.json"
TIME_LIMIT_S = 10


def cases(study, archive_k):
    if study == "archive":
        with tarfile.open(ARCHIVE, "r:gz") as archive:
            rows = json.loads(archive.extractfile(MANIFEST).read())["files"]
        for row in sorted(rows, key=lambda entry: entry["path"]):
            cell = row["cell"]
            if row["subset"] == "test" and cell["N"] == 200 and cell["M"] == 5 and cell["f"] in (0.25, 0.5):
                params = {**cell, "seed": row["seed"]}
                yield instance_id(**params), generate_instance(**params), archive_k, row["sha256"]
    else:
        if study == "demo":
            items = [[[profit, 4], [profit - 1, 4]] for profit in (12, 11, 3, 2)]
            budget, batches = 9, 2
        else:
            items = [[[100, 9]], [[1, 1]], [[1, 1]]]
            budget, batches = 10, 3
        yield study, InstanceModel(
            N=len(items), M=len(items[0]), B=budget, items=items,
            correlation="uncorrelated", f=0.5, seed=0,
        ), batches, ""


def solve_case(name, instance, batches, manifest_sha256, config):
    common = {"k": batches, "sub_solver_threads": 1}
    hld_params = {
        **common, "n_iter": config["n_iter"], "alpha": config["alpha"],
        "lambda_max_override": config["lambda_max"],
    }
    solvers = (
        HighsAdapter(threads=1, mip_rel_gap=0),
        PartitionOptimalAdapter(**common),
        HldAdapter(**hld_params),
        GuardedHldAdapter(**hld_params),
    )
    payload = json.dumps(instance.model_dump(mode="json"), separators=(",", ":")).encode()
    payload_sha256 = hashlib.sha256(payload).hexdigest()
    optimum = None
    for solver in solvers:
        started = time.perf_counter()
        result = solver.solve(instance, time_limit_s=TIME_LIMIT_S, random_seed=instance.seed)
        wall_s = time.perf_counter() - started
        violation = ""
        try:
            validate_solution(instance, result)
        except InvalidSolutionError as error:
            violation = str(error)
        feasible = not violation and result.status not in (SolverStatus.ERROR, SolverStatus.INFEASIBLE)
        if feasible and solver.name == "highs" and result.status == SolverStatus.OPTIMAL:
            optimum = result.profit
        meta = result.solver_metadata
        budgets = [batch["B_k"] for batch in meta.get("phase2_allocation", [])]
        yield {
            "id": name, "N": instance.N, "M": instance.M, "seed": instance.seed,
            "correlation": instance.correlation, "f": instance.f, "budget": instance.B, "K": batches,
            "method": solver.name, "profit": result.profit, "cost": result.total_cost,
            "status": result.status, "feasible": int(feasible), "violation": violation,
            "highs_optimum": optimum,
            "gap_pct": round(100 * (optimum - result.profit) / optimum, 8) if feasible and optimum else None,
            "wall_s": round(wall_s, 6), "limit_s": TIME_LIMIT_S,
            "lambda_est": meta.get("lambda_est"), "guard_decision": meta.get("decision"),
            "sum_hld_caps": sum(budgets) if budgets else None,
            "hld_caps": " ".join(map(str, budgets)) if instance.N <= 4 else None,
            "input_json_sha256": payload_sha256, "manifest_gzip_sha256": manifest_sha256,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("demo", "archive", "rounding"), nargs="?", default="demo")
    args = parser.parse_args()
    if args.study == "archive" and not ARCHIVE.is_file():
        parser.error("download the archived manifest with bash setup.sh --data")
    config = json.loads(CONFIG.read_text())
    writer = None
    for name, instance, batches, checksum in cases(args.study, config["k"]):
        for row in solve_case(name, instance, batches, checksum, config):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
    if writer is None:
        parser.error("no matching inputs in the archive manifest")


if __name__ == "__main__":
    main()
