"""One-layer QTG on integer 0–1 knapsacks without a dense statevector.

Computes the mean at each trial angle by a weighted load DP. Draws original
bitstrings from the final ideal distribution by rejection sampling from the
QTG preparation. Threshold probabilities are estimated from accepted draws.
"""

from __future__ import annotations

from fractions import Fraction
from functools import reduce
from math import gcd, sqrt, tau

import numpy as np


MAX_LOAD_STATES = 2_000_000
MAX_CELL_UPDATES = 600_000_000


def preparation(weights, values, capacity):
    """Return the demo's stable profit/weight order and bias-2 branch probabilities."""
    order = np.array(sorted(range(len(weights)),
                            key=lambda i: Fraction(values[i], weights[i]), reverse=True))
    remaining = capacity
    take_probability = np.full(len(weights), 0.25)
    for pos, item in enumerate(order):
        if weights[item] <= remaining:
            remaining -= weights[item]
            take_probability[pos] = 0.75
    return order, take_probability


def load_moments(weights, values, capacity, take_probability, phase_index, grid, *,
                 profit_unit=1, reduced_l2=None):
    """Compute E_q[exp(-iγV)] and E_q[V exp(-iγV)] on a phase-angle grid."""
    amplitude_mass = np.zeros(capacity + 1, dtype=np.complex128)
    profit_mass = np.zeros_like(amplitude_mass)
    amplitude_mass[0] = 1
    upper = 0
    for weight, value, take in zip(weights, values, take_probability, strict=True):
        if weight > capacity:
            continue
        count = min(upper, capacity - weight) + 1
        if reduced_l2 is None:
            phase_argument = (phase_index * int(value)) % grid
        else:
            phase_argument = phase_index * (int(value) // profit_unit) / reduced_l2
        phase = np.exp((-1j * tau / grid) * phase_argument)
        kept_amplitude = (take * phase) * amplitude_mass[:count]
        kept_profit = (take * phase) * profit_mass[:count] + value * kept_amplitude
        amplitude_mass[:count] *= 1 - take
        profit_mass[:count] *= 1 - take
        amplitude_mass[weight:weight + count] += kept_amplitude
        profit_mass[weight:weight + count] += kept_profit
        upper = min(capacity, upper + weight)
    return complex(amplitude_mass.sum()), complex(profit_mass.sum())


def draw_preparation(weights, values, capacity, order, take_probability, rng, size):
    loads = np.zeros(size, dtype=np.int64)
    profits = np.zeros(size, dtype=np.int64)
    choices = np.zeros((size, len(weights)), dtype=np.bool_)
    for item, take in zip(order, take_probability, strict=True):
        pick = (rng.random(size) < take) & (weights[item] <= capacity - loads)
        choices[:, item] = pick
        loads += pick * weights[item]
        profits += pick * values[item]
    return choices, loads, profits


def sample_metrics(choices, loads, profits, optimum, expected, *, include_samples):
    attempts = len(profits)
    optimal_count = int(np.count_nonzero(profits == optimum))
    threshold = (9 * optimum + 9) // 10
    near_count = int(np.count_nonzero(profits >= threshold))
    best = int(np.argmax(profits))
    if int(profits[best]) > optimum or expected > optimum + 1e-9 * max(optimum, 1):
        raise ValueError("Sample or expected objective exceeds supplied optimum")
    return {
        "attempts": attempts,
        "p_feasible": 1.0,
        "expected_value_exact": float(expected),
        "expected_value_ratio_per_attempt": float(expected / optimum) if optimum else None,
        "expected_value_sample": float(profits.mean()),
        "expected_value_ratio_sample": float(profits.mean() / optimum) if optimum else None,
        "near_count": near_count,
        "p90_per_attempt": near_count / attempts,
        "optimal_count": optimal_count,
        "p_opt_per_attempt": optimal_count / attempts,
        "best_value": int(profits[best]),
        "best_cost": int(loads[best]),
        "best_bits": choices[best].astype(int).tolist(),
        "best_items": np.flatnonzero(choices[best]).tolist(),
        **({"samples": [
            {"items": np.flatnonzero(item).tolist(), "cost": int(load), "value": int(value)}
            for item, load, value in zip(choices, loads, profits, strict=True)
        ]} if include_samples else {}),
    }


def evaluate(weights, values, capacity, optimal_value, *, grid=24, attempts=1024,
             seed=2026, include_samples=False, phase_scale="none"):
    """Fit ideal p=1 to the best full-grid mean and independently sample p=0 and p=1.

    The grid includes zero. Beta always ranges over [0, 2π). Gamma uses
    [0, 2π) with phase_scale="none", or [0, 2π / ||values||_2) with "l2".
    Item identifiers in samples are zero-based. Raw threshold frequencies are
    shot estimates, while the expected profit is from the weighted load DP.
    """
    weights, values = tuple(weights), tuple(values)
    if not weights or len(weights) != len(values):
        raise ValueError("Supply the same positive number of weights and values")
    if any(type(x) is not int or x <= 0 for x in (*weights, *values, capacity)):
        raise ValueError("Weights, values and capacity must be positive integers")
    if type(optimal_value) is not int or not 0 <= optimal_value <= sum(values):
        raise ValueError("Supply a nonnegative integer optimum for the original instance")
    if max(sum(weights), sum(values), capacity) >= 2**53:
        raise ValueError("Coefficients exceed the exact-integer range of the evaluator")
    if type(grid) is not int or grid < 2 or type(attempts) is not int or attempts < 1:
        raise ValueError("Grid size must be at least 2 and attempts at least 1")
    if phase_scale not in {"none", "l2"}:
        raise ValueError("phase_scale must be 'none' or 'l2'")

    profit_unit = reduce(gcd, values) if phase_scale == "l2" else 1
    reduced_l2 = sqrt(sum((value // profit_unit)**2 for value in values)) if phase_scale == "l2" else None
    angle_denominator = reduced_l2 * profit_unit if reduced_l2 is not None else 1

    unit = reduce(gcd, weights)
    load_capacity = min(capacity // unit, sum(weights) // unit)
    load_states = load_capacity + 1
    if load_states > MAX_LOAD_STATES or load_states * len(weights) * grid > MAX_CELL_UPDATES:
        raise ValueError(f"Load DP budget exceeded: {load_states:,} states after exact weight gcd {unit}, "
                         f"{len(weights)} items and {grid} phase angles")
    order, take_probability = preparation(weights, values, capacity)
    weights, values = np.asarray(weights, dtype=np.int64), np.asarray(values, dtype=np.int64)
    phase_weights = weights[order] // unit
    phase_values = values[order]

    mass, initial_moment = load_moments(phase_weights, phase_values, load_capacity, take_probability, 0, grid)
    if not np.isclose(mass, 1, rtol=0, atol=1e-10):
        raise RuntimeError("The QTG preparation probability mass does not sum to one")
    initial_mean = initial_moment.real
    beta_effect = np.expm1(-1j * (tau / grid) * np.arange(grid))
    best_mean, best_phase, best_beta, best_amplitude = initial_mean, 0, 0, 0j
    for phase_index in range(1, grid):
        overlap, weighted = load_moments(phase_weights, phase_values, load_capacity,
                                          take_probability, phase_index, grid,
                                          profit_unit=profit_unit, reduced_l2=reduced_l2)
        adjustment = beta_effect * overlap
        means = (1 + np.abs(adjustment)**2) * initial_mean + 2 * np.real(adjustment * weighted.conjugate())
        beta_index = int(np.argmax(means))
        if means[beta_index] > best_mean + 1e-12 * max(initial_mean, 1):
            best_mean, best_phase, best_beta = float(means[beta_index]), phase_index, beta_index
            best_amplitude = complex(adjustment[beta_index])

    rng0, rng1 = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(2))
    initial = draw_preparation(weights, values, capacity, order, take_probability, rng0, attempts)
    final_choices, final_loads, final_values = [], [], []
    proposed = 0
    remaining = attempts
    envelope = (1 + abs(best_amplitude))**2
    while remaining:
        size = min(4096, max(16, int(np.ceil(remaining * envelope))))
        choices, loads, profits = draw_preparation(weights, values, capacity, order, take_probability, rng1, size)
        if reduced_l2 is None:
            phase_arguments = (profits % grid) * best_phase % grid
        else:
            phase_arguments = (profits // profit_unit) * (best_phase / reduced_l2)
        phases = np.exp((-1j * tau / grid) * phase_arguments)
        accepted = np.flatnonzero(rng1.random(size) < np.abs(phases + best_amplitude)**2 / envelope)
        take = accepted[:remaining]
        final_choices.append(choices[take])
        final_loads.append(loads[take])
        final_values.append(profits[take])
        proposed += size if len(take) < remaining else int(take[-1]) + 1
        remaining -= len(take)

    final = tuple(np.concatenate(parts) for parts in (final_choices, final_loads, final_values))
    if int(final[1].max()) > capacity:
        raise RuntimeError("QTG branch sampling produced an infeasible decision")
    protocol = {
        "method": "qtg_moments",
        "ratio_source": "exact_load_moments",
        "threshold_probability_source": "decoded_samples",
        "weight_gcd": unit,
        "load_states": load_states,
        "sample_seed": seed,
    }
    return [
        {**protocol, "depth": 0, "grid": None, "evaluations": 0,
         "gamma": 0.0, "beta": 0.0, "bias": 2,
         **sample_metrics(*initial, optimal_value, initial_mean, include_samples=include_samples)},
        {**protocol, "method": "qtg_moments_l2" if phase_scale == "l2" else "qtg_moments",
         "depth": 1, "grid": grid, "evaluations": grid * grid,
         "phase_scale": phase_scale, "phase_denominator": angle_denominator,
         "gamma": best_phase * tau / (grid * angle_denominator), "beta": best_beta * tau / grid, "bias": 2,
         "simulator_proposals": proposed,
         **sample_metrics(*final, optimal_value, best_mean, include_samples=include_samples)},
    ]
