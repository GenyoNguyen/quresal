"""Re-evaluate the released Copula circuits with exact spectator marginalization."""

from __future__ import annotations

import argparse
import csv
import ctypes
import math
import os
import shlex
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .nlopt_exact import bobyqa


def load_items(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    lines = path.read_text().splitlines()
    items = [tuple(map(int, row.split()[1:])) for row in lines[1:-1]]
    capacity = int(lines[-1])

    # Tie order is material for the mixer. Match the released partition rule.
    def partition_sort(low: int, high: int) -> None:
        if low >= high:
            return
        pivot_profit, pivot_weight = items[high]
        pivot_ratio = pivot_profit / pivot_weight
        boundary = low
        for index in range(low, high):
            profit, weight = items[index]
            if profit / weight >= pivot_ratio:
                items[boundary], items[index] = items[index], items[boundary]
                boundary += 1
        items[boundary], items[high] = items[high], items[boundary]
        partition_sort(low, boundary - 1)
        partition_sort(boundary + 1, high)

    partition_sort(0, len(items) - 1)
    profit, weight = np.asarray(items, dtype=np.int64).T
    return profit, weight, capacity


def knapsack_scores(profit: np.ndarray, weight: np.ndarray, capacity: int) -> tuple[int, int, int]:
    """Return exact optimum, VG value, and the first item that breaks lazy greedy."""
    optimum = np.zeros(capacity + 1, dtype=np.int64)
    remaining = capacity
    prefix = 0
    greedy = 0
    stop = None
    for index, (value, cost) in enumerate(zip(profit.tolist(), weight.tolist(), strict=True)):
        prefix += cost
        if stop is None and prefix > capacity:
            stop = index
        if cost <= remaining:
            greedy += value
            remaining -= cost
        if cost <= capacity:
            optimum[cost:] = np.maximum(optimum[cost:], optimum[:-cost] + value)
    if stop is None:
        raise ValueError("released benchmark expects total weight above capacity")
    return int(optimum[-1]), greedy, stop


def released_edges(n: int) -> tuple[tuple[int, int], ...]:
    """The conditional bounds in the pinned C evaluate to constants for n >= 5."""
    if n < 5:
        raise ValueError("the released mixer is evaluated here only at n >= 5")
    first = [(1, 2), (3, 4)]
    second = [(0, 1), (2, 3)]
    wrap = (n - 1, 0)
    return tuple(first + [wrap] + second if n % 2 == 0 else first + second + [wrap])


def ry(probability: float) -> np.ndarray:
    left, right = math.sqrt(1 - probability), math.sqrt(probability)
    return np.array([[left, -right], [right, left]])


@dataclass
class PairGate:
    basis: np.ndarray
    rotation: np.ndarray

    def matrices(self, beta: np.ndarray) -> np.ndarray:
        """Local R · RZ_u(4 beta) RZ_v(4 beta) · R^T in little-endian order."""
        first_phase = np.exp(-4j * beta)
        phases = np.stack((first_phase, np.ones_like(first_phase),
                           np.ones_like(first_phase), first_phase.conj()), axis=-1)
        return (self.rotation * phases[..., None, :]) @ self.rotation.T


def pair_gate(
    edge: tuple[int, int], active: np.ndarray, probabilities: np.ndarray, theta: float,
) -> PairGate:
    first, second = edge
    prob_first, prob_second = probabilities[[first, second]]
    correlation = theta * prob_second * (1 - prob_second)
    conditioned = (prob_second - prob_first * correlation,
                   prob_second + (1 - prob_first) * correlation)
    control_first = np.kron(np.eye(2), ry(prob_first))
    control_second = np.zeros((4, 4))
    for control, probability in enumerate(conditioned):
        index = np.array([control, control + 2])
        control_second[np.ix_(index, index)] = ry(probability)
    rotation = control_second @ control_first

    first_bit = 1 << int(active.searchsorted(first))
    second_bit = 1 << int(active.searchsorted(second))
    labels = np.arange(1 << len(active))
    base = labels[labels & (first_bit | second_bit) == 0]
    basis = base[:, None] | np.array([0, first_bit, second_bit, first_bit | second_bit])
    return PairGate(basis, rotation)


def spectator_distribution(
    profit: np.ndarray, weight: np.ndarray, probabilities: np.ndarray, capacity: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Joint classical distribution of spectator load and profit, on feasible loads."""
    distribution = {(0, 0): 1.0}
    for value, cost, probability in zip(profit.tolist(), weight.tolist(), probabilities.tolist(), strict=True):
        following: defaultdict[tuple[int, int], float] = defaultdict(float)
        for (load, reward), mass in distribution.items():
            following[load, reward] += mass * (1 - probability)
            if load + cost <= capacity:
                following[load + cost, reward + value] += mass * probability
        distribution = following
    load, reward = np.asarray(list(distribution), dtype=np.int64).T
    return load, reward, np.fromiter(distribution.values(), dtype=float)


@dataclass
class CompressedCircuit:
    initial: np.ndarray
    profit: np.ndarray
    marginals: np.ndarray
    gates: list[PairGate]
    optimum: int
    greedy: int
    grid_size: int

    def simulate(self, angles: np.ndarray) -> np.ndarray:
        state = self.initial.astype(complex)
        for gamma, beta in angles.reshape(-1, 2):
            state *= np.exp(-1j * gamma * self.profit)
            for gate in self.gates:
                state[gate.basis] = state[gate.basis] @ gate.matrices(beta).T
        return np.abs(state) ** 2

    def native_simulator(self, library_path: Path):
        """Bind constant arrays once and reuse one probability buffer per trial."""
        library = ctypes.CDLL(str(library_path.resolve()))
        kernel = library.copula_probabilities
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        integers = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
        size = ctypes.c_size_t
        kernel.argtypes = [size, size, size, doubles, doubles, integers, integers, doubles, doubles]
        kernel.restype = None
        basis = np.ascontiguousarray([gate.basis for gate in self.gates], dtype=np.int64)
        rotations = np.ascontiguousarray([gate.rotation for gate in self.gates], dtype=np.float64)
        output = np.empty(len(self.initial))

        def simulate(angles: np.ndarray) -> np.ndarray:
            kernel(len(self.initial), len(angles) // 2, len(self.gates), angles,
                   self.initial, self.profit, basis, rotations, output)
            return output

        return simulate

    def grid_initializers(self, max_depth: int) -> tuple[np.ndarray, np.ndarray]:
        """Cache the prefix starting angles shared by all depth configurations."""
        grid = np.arange(self.grid_size) * (2 * np.pi / self.grid_size)
        grid_phases = np.exp(-1j * grid[:, None] * self.profit)
        dimension = len(self.initial)
        mixers = np.broadcast_to(np.eye(dimension), (len(grid), dimension, dimension)).astype(complex)
        for gate in self.gates:
            mixers[:, gate.basis, :] = np.einsum(
                "gij,gbjk->gbik", gate.matrices(grid), mixers[:, gate.basis, :],
            )
        state = self.initial.astype(complex)
        prefix = np.empty((max_depth, 2))
        scores = np.empty(max_depth)
        for layer in range(max_depth):
            # Candidate order matches C: gamma outside beta. Later layers at zero
            # are the identity. They can be dropped before scoring each prefix.
            phased = (grid_phases * state).T
            mixed = (mixers @ phased).transpose(2, 0, 1)
            objective = (np.abs(mixed) ** 2) @ self.marginals[:, 0]
            gamma_index, beta_index = np.unravel_index(objective.argmax(), objective.shape)
            prefix[layer] = grid[[gamma_index, beta_index]]
            scores[layer] = objective[gamma_index, beta_index]
            state = mixed[gamma_index, beta_index]
        return prefix, scores


def prepare(path: Path, grid_size: int, sensitivity: float, correlation: float) -> CompressedCircuit:
    profit, weight, capacity = load_items(path)
    optimum, greedy, stop = knapsack_scores(profit, weight, capacity)
    ratio = profit / weight
    odds = float(weight.sum()) / capacity - 1
    probabilities = 1 / (1 + odds * np.exp(-sensitivity * (ratio - ratio[stop])))
    edges = released_edges(len(profit))
    active = np.array(sorted({q for edge in edges for q in edge}))
    spectator = np.setdiff1d(np.arange(len(profit)), active)
    bits = (np.arange(1 << len(active))[:, None] >> np.arange(len(active))) & 1
    active_profit = bits @ profit[active]
    active_weight = bits @ weight[active]
    marginals = np.zeros((len(bits), 4))
    load, reward, mass = spectator_distribution(
        profit[spectator], weight[spectator], probabilities[spectator], capacity,
    )
    for i, (value, cost) in enumerate(zip(active_profit, active_weight, strict=True)):
        fit = load + cost <= capacity
        total = reward + value
        marginals[i] = (
            float(mass[fit] @ total[fit]),
            float(mass[fit].sum()),
            float(mass[fit & (total == optimum)].sum()),
            float(mass[fit & (total > greedy)].sum()),
        )
    initial = np.prod(np.sqrt(np.where(bits, probabilities[active], 1 - probabilities[active])), axis=1)
    gates = [pair_gate(edge, active, probabilities, correlation) for edge in edges]
    return CompressedCircuit(initial, active_profit, marginals, gates, optimum, greedy, grid_size)


def configurations(source: Path, sizes: list[int]) -> dict[int, tuple[str, int, float, float]]:
    result = {}
    for config in (source / "benchmark_instances").glob("benchmark_instance_n*_g*.txt"):
        lines = [line.split() for line in config.read_text().splitlines() if line.strip() and not line.startswith("#")]
        settings = {(row[0], *row[3:5], *row[6:8]) for row in lines if row[1] == "copula"}
        if not settings:
            continue
        if len(settings) != 1:
            raise ValueError(f"expected common Copula settings across depths in {config.name}")
        (instance, optimizer, grid, k, theta), = settings
        with (source / "instances" / instance / "test.in").open() as instance_file:
            n = int(instance_file.readline())
        # The author files for n16 and n17 reference the opposite sizes.
        if n not in sizes:
            continue
        if n in result:
            raise ValueError(f"more than one author Copula configuration for n={n}")
        if optimizer != "powell":
            raise ValueError(f"expected BOBYQA ('powell') for n={n}, got {optimizer}")
        result[n] = instance, int(grid), float(k), float(theta)
    if set(result) != set(sizes):
        raise ValueError(f"missing author configuration for n={sorted(set(sizes) - set(result))}")
    return dict(sorted(result.items()))


def evaluate_size(
    source: Path, library: Path, kernel: Path, n: int,
    config: tuple[str, int, float, float], max_depth: int,
):
    instance, grid_size, sensitivity, correlation = config
    case_dir = source / "instances" / instance
    circuit = prepare(case_dir / "test.in", grid_size, sensitivity, correlation)
    published = {
        depth: case_dir / "copula" / f"p_{depth}" / "powell" / "results.txt"
        for depth in range(1, max_depth + 1)
    }
    published = {depth: path for depth, path in published.items() if path.is_file()}
    initializers, grid_scores = circuit.grid_initializers(max(published))
    simulate = circuit.native_simulator(kernel)
    for depth, archive in published.items():
        start = initializers[:depth].ravel()
        started = time.perf_counter()
        objective = lambda angles: -float(simulate(angles) @ circuit.marginals[:, 0])
        angles, status, evaluations = bobyqa(library, objective, start)
        expected, feasible, optimal, beats_greedy = simulate(angles) @ circuit.marginals
        _, optimum_check, _, archived_ratio, archived_beat = map(float, archive.read_text().splitlines())
        if optimum_check != circuit.optimum:
            raise ValueError(f"optimum differs for {instance}")
        yield {
            "items": n,
            "instance": instance,
            "method": "copula",
            "depth": depth,
            "grid_per_angle": grid_size,
            "active_qubits": int(math.log2(len(circuit.initial))),
            "active_basis_states": len(circuit.initial),
            "spectator_qubits": n - int(math.log2(len(circuit.initial))),
            "optimum": circuit.optimum,
            "very_greedy_value": circuit.greedy,
            "initial_expected_value": float((circuit.initial ** 2) @ circuit.marginals[:, 0]),
            "grid_expected_value": float(grid_scores[depth - 1]),
            "expected_value": float(expected),
            "expected_ratio": float(expected / circuit.optimum),
            "p_feasible": float(feasible),
            "p_optimal": float(optimal),
            "p_beat_very_greedy": float(beats_greedy),
            "archived_expected_ratio": archived_ratio,
            "archived_p_beat_very_greedy": archived_beat,
            "nlopt_status": status,
            "nlopt_evaluations": evaluations,
            "optimize_seconds": time.perf_counter() - started,
            "grid_angles": " ".join(map(str, start)),
            "optimized_angles": " ".join(map(str, angles)),
        }


def run_size(task) -> list[dict]:
    rows = list(evaluate_size(*task))
    print(f"Copula n={rows[0]['items']}: {len(rows)} depths", file=sys.stderr)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="pinned fa15d73 checkout")
    parser.add_argument("--nlopt", type=Path, required=True, help="compiled libnlopt shared library")
    parser.add_argument("--sizes", type=int, nargs="+", choices=range(5, 25), default=list(range(5, 25)))
    parser.add_argument("--max-depth", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--workers", type=int, default=1, help="independent instance processes")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    with tempfile.TemporaryDirectory(prefix="copula-kernel-") as scratch:
        kernel = Path(scratch) / "copula_kernel.so"
        compiler = shlex.split(os.environ.get("CC", "cc"))
        source = Path(__file__).with_name("copula_kernel.c")
        subprocess.run(
            [*compiler, "-O3", "-fcx-limited-range", "-fPIC", "-shared", str(source), "-lm", "-o", str(kernel)],
            check=True,
        )
        tasks = [(args.source, args.nlopt, kernel, n, config, args.max_depth)
                 for n, config in configurations(args.source, args.sizes).items()]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            batches = pool.map(run_size, tasks)
            with args.csv.open("w", newline="") as output:
                writer = None
                for rows in batches:
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    output.flush()


if __name__ == "__main__":
    main()
