"""Sample full-ring Copula-QAOA on original SKP instances with Aer MPS."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from itertools import product

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator

from .copula_qaoa import copula_rotation, pair_gate, ring_edges


STEEPNESS = 8.0
THETA = -1.0
TRUNCATION_THRESHOLD = 1e-16


def _warm_start(weights: tuple[int, ...], values: tuple[int, ...], capacity: int) -> tuple[list[int], np.ndarray]:
    """Use the statevector demo's exact ratio ordering and logistic initialization."""
    ratios = [Fraction(v, w) for w, v in zip(weights, values, strict=True)]
    order = sorted(range(len(weights)), key=ratios.__getitem__, reverse=True)
    load = 0
    for item in order:
        if load + weights[item] > capacity:
            stop = ratios[item]
            break
        load += weights[item]
    differences = np.array([float(ratios[i] - stop) for i in order])
    log_c = math.log((sum(weights) - capacity) / capacity)
    logits = STEEPNESS * differences - log_c
    return order, np.exp(-np.logaddexp(0.0, -logits))


def _initial_circuit(marginals: np.ndarray) -> QuantumCircuit:
    """The MPS wire order follows descending value-to-weight ratio."""
    circuit = QuantumCircuit(len(marginals))
    for wire, angle in enumerate(2 * np.arcsin(np.sqrt(marginals))):
        circuit.ry(float(angle), wire)
    return circuit


def _one_layer(
    initial: QuantumCircuit, residues: tuple[int, ...], edges: list[tuple[int, int]],
    gates: list[np.ndarray], phase_index: int, grid: int,
) -> QuantumCircuit:
    circuit = initial.copy()
    for wire, value in enumerate(residues):
        phase = (phase_index * value) % grid
        if phase != 0:
            circuit.p(2 * math.pi * phase / grid, wire)
    for edge, gate in zip(edges, gates, strict=True):
        circuit.unitary(gate, list(edge))
    return circuit


def _sample(
    simulator: AerSimulator, circuit: QuantumCircuit, shots: int, seed: int, ordered_weights: np.ndarray,
    ordered_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    measured = circuit.measure_all(inplace=False)
    result = simulator.run(measured, shots=shots, seed_simulator=seed).result()
    if not result.success:
        raise RuntimeError(f"MPS simulation failed: {result.status}")
    counts = result.get_counts()
    multiplicities = np.fromiter(counts.values(), dtype=np.int64)
    if int(multiplicities.sum()) != shots:
        raise RuntimeError("MPS simulation returned an unexpected number of shots")
    # Aer prints the highest classical bit first. Return each mask in wire order.
    bits = (np.frombuffer("".join(counts).encode("ascii"), dtype=np.uint8)
            .reshape(-1, circuit.num_qubits)[:, ::-1] == ord("1"))
    return bits, bits @ ordered_weights, bits @ ordered_values, multiplicities


def _score(
    samples: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], order: list[int],
    capacity: int, optimum: int, attempts: int,
) -> dict:
    bits, weights, values, counts = samples
    feasible = weights <= capacity
    if np.any(values[feasible] > optimum):
        raise ValueError("a feasible measurement exceeds the supplied optimum")
    feasible_count = int(counts[feasible].sum())
    optimal_count = int(counts[feasible & (values == optimum)].sum())
    near_count = int(counts[feasible & (values >= (9 * optimum + 9) // 10)].sum())
    mean_value = float(np.average(np.where(feasible, values, 0), weights=counts))
    best_value = best_cost = best_bits = None
    if feasible_count:
        candidates = np.flatnonzero(feasible)
        best = int(candidates[np.argmax(values[candidates])])
        best_value, best_cost = int(values[best]), int(weights[best])
        selection = ["0"] * len(order)
        for wire, item in enumerate(order):
            selection[item] = str(int(bits[best, wire]))
        best_bits = "".join(selection)
    return {
        "p_feasible": feasible_count / attempts,
        "expected_feasible_value_per_attempt": mean_value,
        "expected_value_ratio_per_attempt": mean_value / optimum if optimum else None,
        "p90_per_attempt": near_count / attempts,
        "p_opt_per_attempt": optimal_count / attempts,
        "feasible_count": feasible_count,
        "near_optimal_count": near_count,
        "optimal_count": optimal_count,
        "best_value": best_value,
        "best_bits": best_bits,
        "best_cost": best_cost,
    }


def evaluate(
    weights, values, capacity, optimal_value, *, grid: int = 5, train_shots: int = 128,
    attempts: int = 1024, seed: int = 2026,
) -> list[dict]:
    """Return independent p=0 and p=1 sample estimates on the same full instance."""
    weights, values = tuple(weights), tuple(values)
    if len(weights) != len(values) or len(weights) < 2:
        raise ValueError("provide equally sized weights and values for at least two items")
    if any(type(x) is not int or x <= 0 for x in (*weights, *values, capacity)):
        raise ValueError("weights, values and capacity must be positive integers")
    if capacity >= sum(weights) or max(sum(weights), sum(values)) > np.iinfo(np.int64).max:
        raise ValueError("the capacity must be binding and total weights and values must fit in int64")
    if type(optimal_value) is not int or not 0 <= optimal_value <= sum(values):
        raise ValueError("supply an exact nonnegative original optimum")
    if any(type(x) is not int for x in (grid, train_shots, attempts, seed)) or min(train_shots, attempts) < 1:
        raise ValueError("grid, train_shots, attempts and seed must be integers, with positive shot counts")
    if not 2 <= grid <= 129:
        raise ValueError("use 2–129 grid points per angle")

    order, marginals = _warm_start(weights, values, capacity)
    ordered_weights = np.asarray([weights[i] for i in order], dtype=np.int64)
    ordered_values = np.asarray([values[i] for i in order], dtype=np.int64)
    value_gcd = math.gcd(*values)
    residues = tuple((values[i] // value_gcd) % grid for i in order)
    initial = _initial_circuit(marginals)
    edges = ring_edges(list(range(len(order))))
    rotations = [copula_rotation(marginals[i], marginals[j], THETA) for i, j in edges]
    beta_gates = [[pair_gate(rotation, math.pi * beta / grid) for rotation in rotations] for beta in range(grid)]
    simulator = AerSimulator(
        method="matrix_product_state", mps_sample_measure_algorithm="mps_apply_measure",
        mps_omp_threads=1, max_parallel_threads=1, max_parallel_shots=1,
        matrix_product_state_truncation_threshold=TRUNCATION_THRESHOLD,
    )
    seeds = iter(random.Random(seed).sample(range(1, 2**31 - 1), grid**2 + 2))
    eval_seeds = (next(seeds), next(seeds))
    best_reward = -math.inf
    for g, b in product(range(grid), repeat=2):
        candidate = _one_layer(initial, residues, edges, beta_gates[b], g, grid)
        train_seed = next(seeds)
        _, load, profit, counts = _sample(simulator, candidate, train_shots, train_seed, ordered_weights, ordered_values)
        reward = float(np.average(np.where(load <= capacity, profit, 0), weights=counts))
        if reward > best_reward:
            best_reward, best_circuit, best_indices, best_train_seed = reward, candidate, (g, b), train_seed

    rows = []
    for depth, circuit in enumerate((initial, best_circuit)):
        draw_seed = eval_seeds[depth]
        samples = _sample(simulator, circuit, attempts, draw_seed, ordered_weights, ordered_values)
        g, b = best_indices if depth else (0, 0)
        rows.append({
            "method": "mohseni_copula_mps" if depth else "mohseni_warm_start_mps",
            "depth": depth,
            "attempts": attempts,
            "training_evaluations": grid**2 if depth else 0,
            "training_shots": grid**2 * train_shots if depth else 0,
            "backend": "qiskit_aer_matrix_product_state",
            "sampling_protocol": "mps_apply_measure",
            "mps_truncation_threshold": TRUNCATION_THRESHOLD,
            "sampling_seed": seed,
            "draw_seed": draw_seed,
            "grid": grid,
            "train_shots_per_evaluation": train_shots if depth else 0,
            "best_training_seed": best_train_seed if depth else None,
            "best_training_reward": best_reward if depth else None,
            "gamma_index": g,
            "beta_index": b,
            "gamma": math.pi * g / (grid * value_gcd),
            "beta": math.pi * b / grid,
            "theta": THETA if depth else None,
            "steepness": STEEPNESS,
            "value_gcd": value_gcd,
            **_score(samples, order, capacity, optimal_value, attempts),
        })
    return rows
