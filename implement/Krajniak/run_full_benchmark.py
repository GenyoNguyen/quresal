"""Rerun the published Selective-MCKP test grid using the v1.1.2 adapters."""

import argparse
import collections
import csv
import fcntl
import hashlib
import json
import sqlite3
import tarfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import closing
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / ".zenodo-data.tar.gz"
PUBLISHED = "knapsack-hld-dataset-v1.2/results/final_experiments_pinned_unpacked"
INVENTORIES = {
    "hld": "results.csv",
    "partition_optimal": "partition_optimal_refreshed.csv",
    "highs": "highs_baseline_maxN10000.csv",
}
LIMIT = 60
SEED = 7
FIELDS = (
    "method", "instance_id", "N", "M", "correlation", "f", "seed",
    "budget", "profit", "cost", "status", "error", "wall_s", "solver_wall_s",
    "mip_gap", "dual_bound", "published_profit", "published_status",
)


def load_inventory():
    with tarfile.open(ARCHIVE) as archive:
        rows = {}
        for method, name in INVENTORIES.items():
            member = archive.extractfile(f"{PUBLISHED}/{name}")
            with member:
                rows[method] = list(csv.DictReader(line.decode() for line in member))
            expected_sizes = (1000, 10000) if method == "highs" else (1000, 10000, 100000)
            counts = collections.Counter(int(row["N"]) for row in rows[method])
            unique = {row["instance_id"] for row in rows[method]}
            if counts != dict.fromkeys(expected_sizes, 2100) or len(unique) != len(rows[method]):
                raise ValueError(f"unexpected published inventory for {method}: {counts}")
            if any(row["subset"] != "test" or row["solver"] != method for row in rows[method]):
                raise ValueError(f"unexpected solver or subset in {name}")
    hld_ids = {row["instance_id"] for row in rows["hld"]}
    if hld_ids != {row["instance_id"] for row in rows["partition_optimal"]}:
        raise ValueError("HLD and Partition-Optimal inputs differ")
    highs_ids = {row["instance_id"] for row in rows["highs"]}
    if highs_ids != {row["instance_id"] for row in rows["hld"] if int(row["N"]) <= 10_000}:
        raise ValueError("HiGHS inputs differ from the corresponding HLD inputs")
    return sorted(
        (row for method in INVENTORIES for row in rows[method]),
        key=lambda row: (int(row["N"]), row["instance_id"], row["solver"]),
    )


def solve_one(row, config):
    from instances.generator import generate_instance
    from solvers import validate_solution
    from solvers.highs import HighsAdapter
    from solvers.hld import HldAdapter

    from heuristics.partition_optimal import PartitionOptimalAdapter

    method = row["solver"]
    params = {
        "N": int(row["N"]), "M": int(row["M"]), "correlation": row["correlation"],
        "f": float(row["f"]), "seed": int(row["seed"]),
    }
    out = {
        "method": method, "instance_id": row["instance_id"], **params,
        "published_profit": row["profit"], "published_status": row["status"],
    }
    start = time.perf_counter()
    try:
        instance = generate_instance(**params)
        out["budget"] = instance.B
        if method == "hld":
            solver = HldAdapter(
                k=config["k"], n_iter=config["n_iter"], alpha=config["alpha"],
                lambda_max_override=config["lambda_max"], sub_solver_threads=1,
            )
        elif method == "partition_optimal":
            solver = PartitionOptimalAdapter(k=8, sub_solver_threads=1)
        else:
            solver = HighsAdapter(threads=1)
        result = solver.solve(instance, time_limit_s=LIMIT, random_seed=SEED)
        validate_solution(instance, result)
        out.update(profit=result.profit, cost=result.total_cost, status=str(result.status),
                   solver_wall_s=result.wall_time_s)
        if method == "highs":
            out.update(mip_gap=result.solver_metadata.get("mip_gap"),
                       dual_bound=result.solver_metadata.get("mip_dual_bound"))
    except Exception as error:
        out.update(status="error", error=f"{type(error).__name__}: {error}")
    out["wall_s"] = round(time.perf_counter() - start, 6)
    return out


def status(db, inventory):
    planned = collections.Counter((int(row["N"]), row["solver"]) for row in inventory)
    actual = collections.defaultdict(collections.Counter)
    for n, method, outcome, count in db.execute(
        "SELECT n, method, status, count(*) FROM runs GROUP BY n, method, status"
    ):
        actual[n, method][outcome] = count
    for n, method in sorted(planned):
        counts = actual[n, method]
        detail = ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
        print(f"N={n:<6} {method:<17} {counts.total():>4}/{planned[n, method]}  {detail}")
    print(f"Total {sum(c.total() for c in actual.values()):,}/{len(inventory):,}")


def export_results(db, output):
    with NamedTemporaryFile(mode="w", newline="", dir=output.parent, delete=False) as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for (payload,) in db.execute("SELECT payload FROM runs ORDER BY n, instance_id, method"):
            writer.writerow(json.loads(payload))
    Path(file.name).replace(output)


def run(db, inventory, job_count, config):
    done = set(db.execute("SELECT method, instance_id FROM runs"))
    remaining = [row for row in inventory if (row["solver"], row["instance_id"]) not in done]
    print(f"{len(remaining):,} remaining, {len(done):,} saved, {job_count} workers", flush=True)
    queue = iter(remaining)
    with ProcessPoolExecutor(max_workers=job_count, mp_context=get_context("spawn")) as pool:
        active = {pool.submit(solve_one, row, config) for row in islice(queue, job_count)}
        while active:
            finished, active = wait(active, return_when=FIRST_COMPLETED)
            for future in finished:
                row = future.result()
                with db:
                    db.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?)", (
                        row["method"], row["instance_id"], row["N"], row["status"], json.dumps(row),
                    ))
                print(f'{row["method"]} {row["instance_id"]} {row["status"]} {row["wall_s"]}s', flush=True)
                following = next(queue, None)
                if following is not None:
                    active.add(pool.submit(solve_one, following, config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "run", "status", "export"))
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--state-dir", type=Path, default=ROOT / ".full-run")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    inventory = load_inventory()
    if args.command == "plan":
        print(f"{len(inventory):,} solver runs on {len({r['instance_id'] for r in inventory}):,} inputs")
        return

    database = args.state_dir / "results.sqlite3"
    if args.command in ("status", "export"):
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            if args.command == "status":
                status(db, inventory)
            else:
                export_results(db, args.state_dir / "partial.csv")
        return

    config = json.loads((ROOT / ".upstream/configs/hld_smac_best.json").read_text())
    protocol = json.dumps({
        "data_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "upstream_commit": "c1764180c027f7e24ae8b134c01b96b15bc291df",
        "time_limit_s": LIMIT, "solver_seed": SEED, "native_threads": 1,
        "hld": config, "partition_optimal_k": 8,
    }, indent=2, sort_keys=True)
    args.state_dir.mkdir(parents=True, exist_ok=True)
    with (args.state_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "A benchmark is already writing to this state directory.\n")
        stamp = args.state_dir / "protocol.json"
        if stamp.exists() and stamp.read_text() != protocol:
            parser.exit(1, "This state directory belongs to a different benchmark protocol.\n")
        stamp.write_text(protocol)
        with closing(sqlite3.connect(database)) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS runs (method TEXT, instance_id TEXT, "
                       "n INTEGER, status TEXT, payload TEXT, PRIMARY KEY(method, instance_id))")
            run(db, inventory, args.jobs, config)
            export_results(db, args.state_dir / "results.csv")
            status(db, inventory)


if __name__ == "__main__":
    main()
