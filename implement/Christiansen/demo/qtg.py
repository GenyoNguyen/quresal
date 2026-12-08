"""QTG preparation and AAM-QAOA in the feasible basis of a 0–1 knapsack."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import tau

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize


@dataclass(frozen=True)
class Knapsack:
    weights: tuple[int, ...]
    values: tuple[int, ...]
    capacity: int

    def __post_init__(self) -> None:
        weights, values = tuple(self.weights), tuple(self.values)
        if not 1 <= len(weights) <= 64 or len(weights) != len(values):
            raise ValueError("weights and values must have the same length, from 1 to 64")
        if any(type(x) is not int or x <= 0 for x in (*weights, *values, self.capacity)):
            raise ValueError("weights, values and capacity must be positive integers")
        if max(sum(weights), self.capacity) > np.iinfo(np.int64).max or sum(values) >= 2**53:
            raise ValueError("the instance exceeds the simulator's numeric range")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class Support:
    masks: NDArray[np.uint64]
    loads: NDArray[np.int64]
    values: NDArray[np.int64]
    initial: NDArray[np.float64]
    greedy_mask: int
    greedy_value: int
    optimum: int
    order: tuple[int, ...]
    capacity: int


@dataclass(frozen=True)
class Metrics:
    p_feasible: float
    p_optimal: float
    expected_value: float
    approximation_ratio: float
    p_beat_greedy: float


@dataclass(frozen=True)
class Fit:
    angles: NDArray[np.float64]
    state: NDArray[np.complex128]
    metrics: Metrics
    grid_evaluations: int
    optimizer_evaluations: int


def make_qtg(
    problem: Knapsack, bias: int = 2, *, uniform_feasible: bool = False,
    max_states: int = 262_144,
) -> Support:
    """Prepare the QTG initial state or the Grover uniform-feasible control.

    Item i is stored in bit i of each mask, regardless of the traversal order.
    Traversal and very-greedy packing use descending exact value/weight ratios,
    with ties resolved by input order. A non-fitting item is always skipped.
    """
    if type(bias) is not int or bias < 0:
        raise ValueError("bias must be a nonnegative integer")
    if type(max_states) is not int or max_states < 1:
        raise ValueError("max_states must be a positive integer")

    ratios = [Fraction(value, weight) for weight, value in zip(problem.weights, problem.values)]
    order = tuple(sorted(range(len(ratios)), key=ratios.__getitem__, reverse=True))
    greedy_mask, greedy_load, greedy_value = 0, 0, 0
    for item in order:
        if greedy_load + problem.weights[item] <= problem.capacity:
            greedy_mask |= 1 << item
            greedy_load += problem.weights[item]
            greedy_value += problem.values[item]

    masks = np.zeros(1, dtype=np.uint64)
    loads = np.zeros(1, dtype=np.int64)
    values = np.zeros(1, dtype=np.int64)
    probabilities = np.ones(1, dtype=np.float64)
    for item in order:
        weight, value = problem.weights[item], problem.values[item]
        bit = 1 << item
        can_include = loads <= problem.capacity - weight
        if len(masks) + np.count_nonzero(can_include) > max_states:
            raise ValueError(f"feasible support exceeds the {max_states:,}-state limit")

        masks = np.concatenate((masks, masks[can_include] | np.uint64(bit)))
        loads = np.concatenate((loads, loads[can_include] + weight))
        values = np.concatenate((values, values[can_include] + value))
        if not uniform_feasible:
            prefer_include = bool(greedy_mask & bit)
            p_include = (1 + bias * prefer_include) / (2 + bias)
            p_skip = (1 + bias * (not prefer_include)) / (2 + bias)
            probabilities = np.concatenate((
                probabilities * np.where(can_include, p_skip, 1.0),
                probabilities[can_include] * p_include,
            ))

    if uniform_feasible:
        probabilities = np.full(len(masks), 1 / len(masks))
    elif np.any(probabilities == 0):
        raise ValueError("branch probabilities underflowed; use a smaller bias")
    return Support(masks, loads, values, np.sqrt(probabilities), greedy_mask, greedy_value,
                   int(values.max()), order, problem.capacity)


def _mix(initial: NDArray[np.float64], state: NDArray[np.complex128], beta: float) -> NDArray[np.complex128]:
    overlap = np.sum(initial * state)
    return state + (np.expm1(-1j * beta) * overlap) * initial


def evolve(support: Support, angles: ArrayLike) -> NDArray[np.complex128]:
    """Apply each (gamma, beta) pair using the raw integer profit spectrum."""
    layers = np.asarray(angles, dtype=np.float64)
    if layers.shape == (0,):
        layers = layers.reshape(0, 2)
    if layers.ndim != 2 or layers.shape[1] != 2 or not np.all(np.isfinite(layers)):
        raise ValueError("angles must be finite (gamma, beta) pairs")

    state = support.initial.astype(np.complex128)
    for gamma, beta in layers:
        phased = np.exp(-1j * gamma * support.values) * state
        state = _mix(support.initial, phased, beta)
    return state


def _expected_value(values: NDArray[np.int64], state: NDArray[np.complex128]) -> float:
    return float(np.sum(values * (state.real**2 + state.imag**2)))


def evaluate(support: Support, state: NDArray[np.complex128]) -> Metrics:
    """Measure probability and value metrics over the entire feasible basis."""
    probabilities = state.real**2 + state.imag**2
    expected = float(np.sum(support.values * probabilities))
    return Metrics(
        p_feasible=float(probabilities.sum()),
        p_optimal=float(probabilities[support.values == support.optimum].sum()),
        expected_value=expected,
        approximation_ratio=expected / support.optimum if support.optimum else 1.0,
        p_beat_greedy=float(probabilities[support.values > support.greedy_value].sum()),
    )


def optimize(
    support: Support, depth: int = 3, *, grid: int = 24, eval_budget: int = 1_000,
    restarts: int = 0, seed: int = 7,
) -> Fit:
    """Append one layer at a time, then jointly refine all active parameters.

    The initial candidate per layer is determined by the two-dimensional grid
    in §IV-B. Optional extra starts are uniformly sampled on the angle torus.
    Each bounded SciPy Powell call uses at most `eval_budget` evaluations.
    """
    minima = {"depth": (depth, 0), "grid": (grid, 2), "eval_budget": (eval_budget, 1),
              "restarts": (restarts, 0), "seed": (seed, 0)}
    for name, (value, minimum) in minima.items():
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    rng = np.random.default_rng(seed)
    angle_grid = np.linspace(0, tau, grid, endpoint=False)
    angles = np.empty((0, 2))
    state = evolve(support, angles)
    best_value = _expected_value(support.values, state)
    optimizer_evaluations = 0
    for active in range(1, depth + 1):
        best_pair = (0.0, 0.0)
        for gamma in angle_grid:
            phased = np.exp(-1j * gamma * support.values) * state
            for beta in angle_grid:
                candidate = _mix(support.initial, phased, beta)
                value = _expected_value(support.values, candidate)
                if value > best_value:
                    best_value, best_pair = value, (gamma, beta)

        best_angles = np.vstack((angles, best_pair)).ravel()
        starts = [best_angles.copy(), *rng.uniform(0, tau, size=(restarts, 2 * active))]

        def objective(candidate_angles: NDArray[np.float64]) -> float:
            nonlocal best_angles, best_value, optimizer_evaluations
            optimizer_evaluations += 1
            candidate = evolve(support, candidate_angles.reshape(-1, 2))
            value = _expected_value(support.values, candidate)
            if value > best_value:
                best_value, best_angles = value, candidate_angles.copy()
            return -value

        for start in starts:
            minimize(objective, start, method="Powell", bounds=[(0, tau)] * (2 * active),
                     options={"maxfev": eval_budget, "xtol": 1e-6, "ftol": 1e-10})
        angles = best_angles.reshape(-1, 2)
        state = evolve(support, angles)
        best_value = _expected_value(support.values, state)

    return Fit(angles, state, evaluate(support, state), depth * grid**2, optimizer_evaluations)
