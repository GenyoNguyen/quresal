"""Rerun the integer-knapsack comparison in Bucher et al., PRA Fig. 5(c)."""

import argparse
import fcntl
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np


WORKSPACE = Path(__file__).resolve().parent
UPSTREAM = WORKSPACE / ".deps" / "fast-qaoa-c"
if not (UPSTREAM / "fastqaoa").is_dir():
    raise SystemExit("Run ./setup.sh to fetch and build FastQAOA v0.2.0.")
sys.path.insert(0, str(UPSTREAM))

from fastqaoa import optimize_qaoa_lbfgs, params, qaoa
from fastqaoa.ctypes.lib import NP_REAL
from problems.integer_knapsack import IntegerKnapsack


SIZES = tuple(range(6, 23, 2))
DEPTHS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
METHODS = {"masked_cost": "default", "quad_penalty_cost": "masked_cost"}
EXPECTED_KEYS = {(method, depth) for method in METHODS for depth in DEPTHS}


def load_checkpoint(path):
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    keys = [(row["qaoa"], row["depth"]) for row in rows]
    if len(keys) != len(set(keys)) or any(key not in EXPECTED_KEYS for key in keys):
        raise ValueError(f"Unexpected benchmark rows in {path}")
    for method in METHODS:
        depths = [depth for qaoa_kind, depth in keys if qaoa_kind == method]
        if tuple(depths) != DEPTHS[:len(depths)]:
            raise ValueError(f"Checkpoint is missing an earlier {method} depth in {path}")
    return rows


def benchmark_instance(size, instance_id, path):
    rows = load_checkpoint(path)
    by_key = {(row["qaoa"], row["depth"]): row for row in rows}
    if len(by_key) == len(EXPECTED_KEYS):
        return 0

    instance = IntegerKnapsack.get_instances()[size][instance_id]
    if instance.id != instance_id:
        raise ValueError(f"Unexpected dataset order for n={size}, id={instance_id}")
    masked = instance.masked_cost()
    _, residual = instance.diagonalized()
    values = -masked.to_numpy()
    feasible = residual.to_numpy() >= 0
    best = values[feasible].max()
    optimal = feasible & (values == best)
    uniform = values.mean()
    if best <= uniform:
        raise ValueError(f"RAAR is undefined for n={size}, id={instance_id}")

    phases = {}
    for method in METHODS:
        diagonal = getattr(instance, method)()
        scale = max(abs(diagonal.min_val), abs(diagonal.max_val))
        phases[method] = diagonal * size / scale
    angles = {method: (np.full(1, 0.1), np.full(1, 0.1)) for method in METHODS}

    added = 0
    for depth in DEPTHS:
        for method, cost_mode in METHODS.items():
            saved = by_key.get((method, depth))
            if saved is not None:
                angles[method] = (saved["betas"], saved["gammas"])
                continue

            betas, gammas = params.interpolate(depth, *angles[method])
            started = perf_counter()
            fit = optimize_qaoa_lbfgs(phases[method], masked, betas, gammas)
            training_s = perf_counter() - started
            angles[method] = (fit.betas, fit.gammas)
            amplitudes = qaoa(phases[method], fit.betas, fit.gammas).to_numpy()
            probabilities = amplitudes.real**2 + amplitudes.imag**2
            if not np.isclose(probabilities.sum(), 1, rtol=0, atol=1e-8):
                raise ArithmeticError(f"Invalid state for n={size}, id={instance_id}, p={depth}, {method}")
            rows.append({
                "n_qubits": size,
                "problem_id": instance_id,
                "depth": depth,
                "qaoa": method,
                "cost": cost_mode,
                "p_opt": float(probabilities[optimal].sum()),
                "p_feasible": float(probabilities[feasible].sum()),
                "raar": float((probabilities @ values - uniform) / (best - uniform)),
                "penalty_lambda": float(instance._penalty) if method == "quad_penalty_cost" else None,
                "optimizer_status": fit.status.name,
                "iterations": fit.it,
                "objective_evaluations": fit.calls,
                "training_s": training_s,
                "betas": fit.betas.tolist(),
                "gammas": fit.gammas.tolist(),
            })
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(rows, allow_nan=False), encoding="utf-8")
            temporary.replace(path)
            added += 1
    instance.decache()
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--sizes", nargs="+", type=int, choices=SIZES, default=SIZES)
    parser.add_argument("--instances", type=int, default=128, help="take the first N archive IDs at each size")
    parser.add_argument("--output", type=Path, default=WORKSPACE / ".deps" / "full-main")
    args = parser.parse_args()
    if args.workers < 1 or args.instances not in range(1, 129):
        parser.error("workers must be positive and instances must be between 1 and 128")
    if NP_REAL is not np.float64:
        parser.error("use the FastQAOA float64 backend for the full benchmark")

    output = args.output.resolve()
    rows_directory = output / "rows"
    rows_directory.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"another benchmark is already writing to {output}")
        pending = []
        for size in sorted(set(args.sizes)):
            for instance_id in range(args.instances):
                path = rows_directory / f"n{size}-i{instance_id}.json"
                if len(load_checkpoint(path)) != len(EXPECTED_KEYS):
                    pending.append((size, instance_id, path))
        print(f"{len(pending)} instances to run or resume, {args.workers} workers, output {output}", flush=True)
        # Spawn workers so they build native statevectors in independent processes.
        with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = {executor.submit(benchmark_instance, *job): job[:2] for job in pending}
            for completed, future in enumerate(as_completed(futures), start=1):
                size, instance_id = futures[future]
                try:
                    added = future.result()
                except Exception:
                    print(f"n={size}, id={instance_id}: failed", file=sys.stderr, flush=True)
                    for pending_future in futures:
                        pending_future.cancel()
                    raise
                print(f"{completed}/{len(pending)}  n={size:2} id={instance_id:3}  +{added:2} fits", flush=True)


if __name__ == "__main__":
    main()
