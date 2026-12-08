"""QUBO and ideal X-mixer primitives adapted from the allocation project's simulator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def bounded_weights(capacity: int) -> tuple[int, ...]:
    """Return binary weights whose subset sums cover exactly 0 through capacity."""
    remaining = capacity
    weights = []
    next_weight = 1
    while remaining > 0:
        weight = min(next_weight, remaining)
        weights.append(weight)
        remaining -= weight
        next_weight *= 2
    return tuple(weights)


@dataclass(frozen=True)
class QUBO:
    variables: tuple[str, ...]
    linear: list[float]
    quadratic: dict[tuple[int, int], float]
    offset: float

    @property
    def n_variables(self) -> int:
        return len(self.variables)

    def to_ising(self) -> tuple[list[float], dict[tuple[int, int], float], float]:
        """Return fields, couplers and offset for spins s=2*x-1."""
        fields = [coefficient / 2 for coefficient in self.linear]
        couplers = {}
        offset = self.offset + math.fsum(self.linear) / 2
        for (i, j), coefficient in self.quadratic.items():
            couplers[i, j] = coefficient / 4
            fields[i] += coefficient / 4
            fields[j] += coefficient / 4
        offset += math.fsum(self.quadratic.values()) / 4
        return fields, couplers, offset

    def energies(self) -> np.ndarray:
        """Return energies indexed by basis state, with variable 0 in the lowest bit."""
        indices = np.arange(1 << self.n_variables, dtype=np.uint64)
        energies = np.full(indices.size, self.offset, dtype=np.float64)
        for i, coefficient in enumerate(self.linear):
            energies += coefficient * ((indices >> i) & 1)
        for (i, j), coefficient in self.quadratic.items():
            energies += coefficient * (((indices >> i) & 1) & ((indices >> j) & 1))
        return energies


def qaoa_probabilities(
    normalized_energies: np.ndarray, n_variables: int, gammas: list[float], betas: list[float],
) -> np.ndarray:
    """Evolve the uniform state under alternating cost phases and X rotations."""
    size = normalized_energies.size
    state = np.full(size, 1 / math.sqrt(size), dtype=np.complex128)
    for gamma, beta in zip(gammas, betas, strict=True):
        state *= np.exp(-1j * gamma * normalized_energies)
        cosine, sine = math.cos(beta), math.sin(beta)
        for i in range(n_variables):
            stride = 1 << i
            blocks = state.reshape(-1, 2 * stride)
            left = blocks[:, :stride].copy()
            right = blocks[:, stride:]
            blocks[:, :stride] = cosine * left - 1j * sine * right
            blocks[:, stride:] = cosine * right - 1j * sine * left
    probabilities = state.real ** 2 + state.imag ** 2
    return probabilities / probabilities.sum()
