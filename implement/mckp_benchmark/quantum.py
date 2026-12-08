"""Ideal one-layer simulations on mandatory single-budget MCKP groups."""

from __future__ import annotations

import math

import numpy as np

from ..BucherQCE.bucher_qce_demo import Sector, rotate_pair_set
from ..BucherQCE.lp_instance import Instance


def _make_sector(groups, capacity):
    columns = []
    costs = []
    weights = []
    for group in groups:
        first = len(costs)
        columns.append(tuple(range(first, first + len(group))))
        for weight, profit in group:
            costs.append(-profit)
            weights.append(weight)
    # All aggregate integer weights, costs and penalty energies must remain
    # distinguishable in the sector simulator's float64 arrays.
    if max(sum(weights) + capacity, 2 * sum(-cost for cost in costs) + 1) >= 2**53:
        raise ValueError("MCKP data exceed the exact integer range of the statevector simulator")
    instance = Instance(
        tuple(f"g{i}_c{j}" for i, group in enumerate(groups) for j in range(len(group))),
        np.asarray(costs, dtype=float),
        0.0,
        tuple(columns),
        (),
        np.asarray([weights], dtype=float),
        np.asarray([capacity], dtype=float),
    )
    return Sector.from_instance(instance)


def _fit_grid(energies, mixer, grid):
    """Fit expectation on identical normalized gamma and beta grids."""
    scale = float(np.ptp(energies)) or 1.0
    normalized = (energies - energies.min()) / scale
    initial = 1 / math.sqrt(energies.size)
    gamma_grid = np.linspace(0, 4 * np.pi, grid, endpoint=False)
    beta_grid = np.linspace(0, 2 * np.pi, grid, endpoint=False)
    best_score = float("inf")
    best = None
    for gamma in gamma_grid:
        phased = initial * np.exp(-1j * gamma * normalized)
        for beta in beta_grid:
            state = mixer(phased, beta)
            probabilities = np.abs(state)**2
            score = float(np.sum(probabilities * normalized))
            if score < best_score:
                best_score = score
                best = (probabilities.ravel(), float(gamma), float(beta))
    probabilities, gamma, beta = best
    return probabilities, {
        "gamma_normalized": gamma,
        "gamma_actual": gamma / scale,
        "beta": beta,
        "objective_evaluations": grid**2,
    }


def _score(
    problem, sector, method, depth, basis, probabilities, *, fit, penalty, attempts, sampling_seed,
):
    probabilities = probabilities / probabilities.sum()
    values = -sector.costs.ravel()[basis]
    feasible = sector.violations.ravel()[basis] == 0
    optimum = problem.optimal_value
    optimal = feasible & (values == optimum)
    threshold = (9 * optimum + 9) // 10
    p_feasible = min(1.0, float(np.sum(probabilities[feasible])))
    p_optimal = min(1.0, float(np.sum(probabilities[optimal])))
    expected_profit = float(np.dot(probabilities[feasible], values[feasible]))
    draws = np.random.default_rng(sampling_seed).choice(
        probabilities.size, size=attempts, p=probabilities,
    )
    feasible_draws = draws[feasible[draws]]
    best_value = best_cost = best_choices = None
    if feasible_draws.size:
        best = feasible_draws[np.argmax(values[feasible_draws])]
        choice_indices = np.unravel_index(int(basis[best]), sector.costs.shape)
        best_choices = [int(index) for index in choice_indices]
        best_value = int(values[best])
        best_cost = sum(group[index][0] for group, index in zip(problem.groups, best_choices, strict=True))
    return {
        "method": method,
        "depth": depth,
        "p_feasible": p_feasible,
        "p_opt_per_attempt": p_optimal,
        "p_90": min(1.0, float(np.sum(probabilities[feasible & (values >= threshold)]))),
        "p_at_least_one_optimum": (
            1.0 if p_optimal >= 1 else -math.expm1(attempts * math.log1p(-p_optimal))
        ),
        "expected_feasible_profit": expected_profit / p_feasible if p_feasible else None,
        "feasible_count": int(feasible_draws.size),
        "optimal_count": int(np.count_nonzero(optimal[draws])),
        "best_value": best_value,
        "best_cost": best_cost,
        "best_choices": best_choices,
        "attempts": attempts,
        "sampling_seed": sampling_seed,
        "state_count": int(probabilities.size),
        "allocated_amplitudes": int(probabilities.size),
        "penalty": penalty,
        **fit,
    }


def run_quantum(problem, *, grid: int, sampling_seed: int, attempts: int) -> list[dict]:
    """Fit QCE IF+XY and a grouped feasible-uniform AAM analogue.

    The AAM analogue uses a uniform superposition on budget-feasible group
    combinations, constructed by enumeration on CPU. It has a Grover rank-one
    mixer and does not implement the QTG preparation circuit.
    """
    if grid < 2 or attempts < 1 or sampling_seed < 0:
        raise ValueError("Use at least two grid points, positive attempts and a nonnegative seed")
    sector = _make_sector(problem.groups, problem.capacity)
    feasible_basis = np.flatnonzero(sector.violations.ravel() == 0)
    if int(-sector.costs.ravel()[feasible_basis].min()) != problem.optimal_value:
        raise ValueError("Sector and independent MCKP solver disagree on the optimum")
    full_basis = np.arange(sector.costs.size)
    # One-hot is preserved by XY. A constant budget-violation penalty strictly
    # larger than the profit range puts all infeasible states above all feasible states.
    penalty = int(np.ptp(sector.costs)) + 1
    if_energies = sector.costs + penalty * sector.violations

    def xy_mixer(phased, beta):
        state = phased.copy()
        for axis, matching in sector.gates:
            rotate_pair_set(state, axis, matching, beta)
        return state

    def grover_mixer(phased, beta):
        # exp(-i beta |s><s|), where |s> is uniform on the feasible basis.
        return phased + np.expm1(-1j * beta) * phased.mean()

    xy_probabilities, xy_fit = _fit_grid(if_energies, xy_mixer, grid)
    aam_probabilities, aam_fit = _fit_grid(sector.costs.ravel()[feasible_basis], grover_mixer, grid)
    baseline_fit = {"gamma_normalized": None, "gamma_actual": None, "beta": None, "objective_evaluations": 0}
    entries = (
        ("bucher_if_xy", 1, full_basis, xy_probabilities, xy_fit, penalty),
        ("grouped_aam", 1, feasible_basis, aam_probabilities, aam_fit, None),
        ("uniform_one_hot", 0, full_basis, np.full(full_basis.size, 1 / full_basis.size), baseline_fit, None),
        (
            "uniform_feasible", 0, feasible_basis,
            np.full(feasible_basis.size, 1 / feasible_basis.size), baseline_fit, None,
        ),
    )
    return [
        _score(problem, sector, method, depth, basis, probabilities, fit=fit, penalty=rho,
               attempts=attempts, sampling_seed=sampling_seed)
        for method, depth, basis, probabilities, fit, rho in entries
    ]
