"""Replay large Prosumer cases on one CUDA device using complex128 amplitudes."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import cupy as cp
import numpy as np

if __package__:
    from .bucher_qce_demo import MAX_STATES, Sector
    from .replay_upstream import compare_instance, iter_instances
else:
    from bucher_qce_demo import MAX_STATES, Sector
    from replay_upstream import compare_instance, iter_instances


FAMILY = "prosumer_problem"
THREADS = 256
MAX_GPU_STATES = 2**26
GPU_POOL_BYTES = 6 * 2**30

KERNELS = cp.RawModule(code=r"""
extern "C" __global__
void phase(double2* state, const double* diagonal, const int count, const double gamma) {
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= count) return;
    double s, c;
    sincos(-gamma * diagonal[k], &s, &c);
    const double2 a = state[k];
    state[k] = make_double2(c * a.x - s * a.y, c * a.y + s * a.x);
}

extern "C" __global__
void xy(double2* state, const int* left, const int* right, const int pairs,
        const int width, const int stride, const int count, const double c, const double s) {
    const int k = blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= count) return;
    const int tiled = k / stride;
    const int pair = tiled % pairs;
    const int offset = (tiled / pairs) * width * stride + k % stride;
    const int ia = offset + left[pair] * stride;
    const int ib = offset + right[pair] * stride;
    const double2 a = state[ia];
    const double2 b = state[ib];
    state[ia] = make_double2(c * a.x + s * b.y, c * a.y - s * b.x);
    state[ib] = make_double2(c * b.x + s * a.y, c * b.y - s * a.x);
}
""")

PROBABILITIES = cp.ElementwiseKernel(
    "complex128 state", "float64 probability",
    "probability = state.real() * state.real() + state.imag() * state.imag()",
    "state_probabilities",
)


def launch_size(count: int) -> tuple[int]:
    return ((count + THREADS - 1) // THREADS,)


class Evaluator:
    """Reuse one state's GPU buffers and precomputed basis values for all depths."""

    def __init__(self) -> None:
        self.phase = KERNELS.get_function("phase")
        self.xy = KERNELS.get_function("xy")
        self.penalties = None

    def prepare(self, sector: Sector, rho: float, eta: float) -> None:
        self.penalties = (rho, eta)
        count = sector.costs.size
        self.count = np.int32(count)
        self.grid = launch_size(count)
        self.state = cp.empty(count, dtype=cp.complex128)
        self.probabilities = cp.empty(count, dtype=cp.float64)
        costs = cp.asarray(sector.costs.ravel())
        violations = cp.asarray(sector.violations.ravel())
        self.diagonal = costs + rho * violations
        self.evaluation = self.diagonal if eta == rho else costs + eta * violations
        feasible = violations == 0
        self.optimum = float(cp.min(cp.where(feasible, costs, cp.inf)))
        self.feasible = feasible.astype(cp.float64)
        self.optimal = (feasible & cp.isclose(costs, self.optimum, rtol=0, atol=1e-9)).astype(cp.float64)
        self.near_optimal = (
            (feasible & (costs <= 0.9 * self.optimum)).astype(cp.float64) if self.optimum < 0 else None
        )

        self.gates = []
        for axis, (left, right) in sector.gates:
            width = sector.costs.shape[axis]
            stride = math.prod(sector.costs.shape[axis + 1:])
            work = count // width * len(left)
            arguments = (
                self.state, cp.asarray(left, dtype=cp.int32), cp.asarray(right, dtype=cp.int32),
                np.int32(len(left)), np.int32(width), np.int32(stride), np.int32(work),
            )
            self.gates.append((launch_size(work), arguments))

    def __call__(
        self, sector: Sector, gammas: np.ndarray, betas: np.ndarray, rho: float, eta: float,
    ) -> dict:
        if self.penalties != (rho, eta):
            self.prepare(sector, rho, eta)
        self.state.fill(1 / math.sqrt(int(self.count)))
        for gamma, beta in zip(gammas, betas, strict=True):
            self.phase(self.grid, (THREADS,), (self.state, self.diagonal, self.count, gamma))
            c, s = np.float64(math.cos(beta)), np.float64(math.sin(beta))
            for grid, arguments in self.gates:
                self.xy(grid, (THREADS,), (*arguments, c, s))
        PROBABILITIES(self.state, self.probabilities)
        total = float(self.probabilities.sum())
        return {
            "exact_optimum": self.optimum,
            "p_opt": float(cp.dot(self.probabilities, self.optimal)) / total,
            "p_feasible": float(cp.dot(self.probabilities, self.feasible)) / total,
            "p90": (
                float(cp.dot(self.probabilities, self.near_optimal)) / total
                if self.near_optimal is not None else None
            ),
            "expected_f": float(cp.dot(self.probabilities, self.evaluation)) / total,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path, help="local checkout of aqarios/multi-constrained-qaoa-data")
    parser.add_argument("--prosumer-csv", type=Path)
    parser.add_argument("--min-states", type=int, default=MAX_STATES + 1)
    parser.add_argument("--max-states", type=int, default=MAX_GPU_STATES)
    parser.add_argument("--instance", help="LP basename for a single-instance replay")
    parser.add_argument("--out", type=Path, default=Path("results/replay_prosumer_gpu.csv"))
    parser.add_argument("--resume", action="store_true", help="skip archive row IDs already in the output")
    args = parser.parse_args()
    if not 1 <= args.min_states <= args.max_states <= MAX_GPU_STATES:
        parser.error(f"require 1 <= min states <= max states <= {MAX_GPU_STATES}")

    cases = [
        (path, optimum, rows)
        for path, optimum, rows in iter_instances(args.repository, FAMILY, prosumer_csv=args.prosumer_csv)
        if args.min_states <= rows[0]["states"] <= args.max_states
        and (args.instance is None or args.instance == path.name)
    ]
    cases.sort(key=lambda item: (item[2][0]["states"], item[0].name))
    if not cases:
        parser.error("no archived cases were selected")

    cp.cuda.Device(0).use()
    free, _ = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    pool.set_limit(size=min(GPU_POOL_BYTES, free // 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    statuses = Counter()
    completed = set()
    append = args.resume and args.out.is_file() and args.out.stat().st_size > 0
    if append:
        with args.out.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                completed.add((row["source_csv"], int(row["csv_line"])))
                statuses[row["status"]] += 1

    with args.out.open("a" if append else "w", newline="", encoding="utf-8") as file:
        writer = None
        for path, optimum, rows in cases:
            remaining = [
                row for row in rows
                if (row["source_csv"], row["csv_row_number"]) not in completed
            ]
            if not remaining:
                continue
            print(f"{path.name}: {rows[0]['states']:,} states, {len(remaining)} depths", flush=True)
            evaluate = Evaluator()
            for result in compare_instance(FAMILY, path, optimum, remaining, args.max_states, evaluate=evaluate):
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(result))
                    if not append:
                        writer.writeheader()
                writer.writerow(result)
                statuses[result["status"]] += 1
                file.flush()
            del evaluate
            pool.free_all_blocks()
    print(f"{args.out}: " + ", ".join(f"{status}={count}" for status, count in sorted(statuses.items())))


if __name__ == "__main__":
    main()
