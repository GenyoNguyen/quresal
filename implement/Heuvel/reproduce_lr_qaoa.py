"""Regenerate the LR-QAOA comparisons in Figs. 3, 5 and 7(a) on fresh instances."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from qubo_core import bounded_weights
from van_den_heuvel_demo import Knapsack, decision_totals, formulations, lr_probabilities


DEPTH = 10
MAX_ITEMS = {"full / v_s": 13, "reduced / v_max": 17, "reduced / v_s": 17, "slackless": 20}
VARIANTS = {"full / v_s": "full_vs", "reduced / v_max": "reduced_vmax",
            "reduced / v_s": "reduced_vs", "slackless": "slackless"}


class CudaLRQAOA:
    """Apply the FP64 X-mixer in place to disjoint pairs of amplitudes."""

    def __init__(self) -> None:
        import cupy as cp

        self.cp = cp
        self.mix = cp.RawKernel(r'''
        extern "C" __global__ void mix(double2* state, int pairs, int stride,
                                      double cosine, double sine) {
            int pair = blockIdx.x * blockDim.x + threadIdx.x;
            if (pair >= pairs) return;
            int low = pair & (stride - 1);
            int left = 2 * (pair - low) + low;
            int right = left + stride;
            double2 a = state[left], b = state[right];
            state[left] = make_double2(cosine * a.x + sine * b.y, cosine * a.y - sine * b.x);
            state[right] = make_double2(cosine * b.x + sine * a.y, cosine * b.y - sine * a.x);
        }
        ''', "mix")

    def probabilities(self, problem, case, weights, values, mixer_sign):
        cp = self.cp
        qubo = case.build_qubo(problem)
        fields, couplers, _ = qubo.to_ising()
        scale = max(abs(coefficient) for coefficient in (*fields, *couplers.values())) or 1.0
        factors = bounded_weights(case.slack_max)
        slack_load = [sum(a for i, a in enumerate(factors) if s & (1 << i)) for s in range(1 << len(factors))]
        residual = cp.asarray(weights)[None, :] + cp.asarray(slack_load)[:, None] - case.target
        energy = float(case.penalty) * residual**2 - cp.asarray(values)[None, :]
        delta = cp.exp((-1j / (scale * DEPTH)) * (energy.ravel() - energy.min()))
        phase = delta.copy()
        state = cp.full(energy.size, 1 / math.sqrt(energy.size), dtype=cp.complex128)
        pairs = energy.size // 2
        grid = ((pairs + 255) // 256,)
        for j in range(DEPTH):
            state *= phase
            beta = 1 - j / DEPTH
            cosine, sine = math.cos(beta), -mixer_sign * math.sin(beta)
            for bit in range(qubo.n_variables):
                self.mix(grid, (256,), (state, np.int32(pairs), np.int32(1 << bit), cosine, sine))
            phase *= delta
        probability = state.real**2 + state.imag**2
        return probability / probability.sum()


def draw_instance(size: int, rng: np.random.Generator) -> tuple[Knapsack, int]:
    """Generate positive integer instances satisfying the paper's assumptions."""
    rejected = 0
    while True:
        weights, values = [tuple(map(int, row)) for row in rng.integers(1, 11, size=(2, size))]
        capacity = 7 * sum(weights) // 10
        if max(weights) < capacity:
            return Knapsack(weights, values, capacity, full_slack_limit=size + capacity.bit_length()), rejected
        rejected += 1


def evaluate(problem: Knapsack, backend: CudaLRQAOA | None, mixer_sign: int = -1) -> list[dict]:
    weights, values = decision_totals(problem)
    feasible = weights <= problem.capacity
    optimum = int(values[feasible].max())
    optimal = feasible & (values == optimum)
    xp = backend.cp if backend else np
    optimal_mask = xp.asarray(optimal)
    size = len(problem.weights)
    rows = []
    slackless = []
    for case in formulations(problem):
        if size > MAX_ITEMS.get(case.name, 0):
            continue
        bits = size + len(bounded_weights(case.slack_max))
        if backend:
            probabilities = backend.probabilities(problem, case, weights, values, mixer_sign)
        else:
            qubo = case.build_qubo(problem)
            probabilities = lr_probabilities(qubo, qubo.energies(), DEPTH, mixer_sign=mixer_sign)
        p_opt = float(probabilities.reshape(-1, len(weights))[:, optimal_mask].sum())
        if case.name == "slackless":
            slackless.append(p_opt)
        else:
            rows.append({"variant": VARIANTS[case.name], "bits": bits, "p_opt": p_opt})
    rows.append({"variant": "slackless", "bits": size, "p_opt": math.fsum(slackless) / len(slackless)})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    summary, fits = [], []
    for axis in ("items", "bits"):
        groups = defaultdict(list)
        for row in rows:
            groups[row["variant"], row[axis]].append(row["p_opt"])
        series = defaultdict(list)
        for (variant, count), probabilities in sorted(groups.items()):
            q10, median, q90 = map(float, np.quantile(probabilities, (0.1, 0.5, 0.9)))
            summary.append({"axis": axis, "count": count, "variant": variant, "samples": len(probabilities),
                            "p10": q10, "median": median, "p90": q90})
            if median > 0 and (axis == "items" or len(probabilities) >= 10):
                series[variant].append((count, math.log2(median)))
        for variant, points in sorted(series.items()):
            if len(points) >= 2:
                slope, intercept = map(float, np.polyfit(*zip(*points), deg=1))
                fits.append({"axis": axis, "variant": variant, "decay_exponent": -slope,
                             "log2_intercept": intercept, "groups": len(points)})
    return summary, fits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("numpy", "cuda"), default="numpy")
    parser.add_argument("--min-items", type=int, default=4)
    parser.add_argument("--max-items", type=int, default=20)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=261106797)
    parser.add_argument("--mixer-sign", type=int, choices=(-1, 1), default=-1,
                        help="sign in exp(sign * i * beta * sum(X))")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if not 4 <= args.min_items <= args.max_items <= 20 or args.samples <= 0 or args.seed < 0:
        parser.error("Use 4–20 items, a positive sample count and a nonnegative seed")
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    backend = CudaLRQAOA() if args.backend == "cuda" else None
    rng = np.random.default_rng(args.seed)
    instances, rows = [], []
    total_rejected = 0
    for size in range(args.min_items, args.max_items + 1):
        for index in range(args.samples):
            problem, rejected = draw_instance(size, rng)
            total_rejected += rejected
            label = f"n{size:02d}-{index:03d}"
            instances.append({"id": label, "weights": problem.weights, "values": problem.values,
                              "capacity": problem.capacity})
            rows.extend({"instance": label, "items": size, **row}
                        for row in evaluate(problem, backend, args.mixer_sign))
        print(f"n={size}: {args.samples} instances", flush=True)
    summary, fits = summarize(rows)
    args.output_dir.mkdir(parents=True)
    manifest = {"seed": args.seed, "depth": DEPTH, "mixer_sign": args.mixer_sign,
                "backend": args.backend, "rejected_draws": total_rejected,
                "instances": instances}
    (args.output_dir / "dataset.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_csv(args.output_dir / "probabilities.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    if fits:
        write_csv(args.output_dir / "fits.csv", fits)
    print(f"{len(instances)} instances, {len(rows)} formulation results in {args.output_dir}")


if __name__ == "__main__":
    main()
