"""Sufficient-penalty QUBO conversion and allocation decoding."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from qiskit_addon_opt_mapper.converters import OptimizationProblemToQubo

from .selective_mckp import SelectiveMckpModel


@dataclass(frozen=True)
class QuboModel:
    """A QUBO produced from an allocation model by Qiskit's mapper."""

    allocation_model: SelectiveMckpModel
    converter: OptimizationProblemToQubo
    linear: np.ndarray
    quadratic: np.ndarray
    constant: float
    variable_names: tuple[str, ...] = ()

    @property
    def number_of_variables(self) -> int:
        return len(self.linear)

    def energy(self, bits: np.ndarray) -> float:
        """Evaluate ``constant + linear @ bits + bits.T @ quadratic @ bits``."""
        return float(self.constant + self.linear @ bits + bits @ self.quadratic @ bits)


def build_qubo(model: SelectiveMckpModel, penalty: float | None = None) -> QuboModel:
    """Convert the constrained binary allocation model to an unconstrained QUBO."""
    total = sum(profit for group in model.data.items for profit, _ in group)
    chosen = total + 1 if penalty is None else penalty
    try:
        valid = (
            type(chosen) in (int, float)
            and math.isfinite(chosen)
            and float(chosen) == chosen
            and float(chosen) > total
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(
            "penalty must be finite, representable and exceed total profits"
        )
    converter = OptimizationProblemToQubo(penalty=float(chosen))
    qubo_problem = converter.convert(model.problem)
    qubo = QuboModel(
        allocation_model=model,
        converter=converter,
        linear=np.asarray(qubo_problem.objective.linear.to_array()).reshape(-1),
        quadratic=np.asarray(qubo_problem.objective.quadratic.to_array()),
        constant=qubo_problem.objective.constant,
        variable_names=tuple(var.name for var in qubo_problem.variables),
    )
    if not all(
        np.isfinite(v).all() for v in (qubo.linear, qubo.quadratic, qubo.constant)
    ):
        raise ValueError("nonfinite QUBO coefficients from penalty conversion")
    return qubo


def interpret_allocation(qubo: QuboModel, bits: np.ndarray) -> np.ndarray:
    """Decode converted bits in mapper order, retaining explicit skip choices."""
    bits = np.asarray(bits)
    if bits.shape != (qubo.number_of_variables,) or not np.isin(bits, (0, 1)).all():
        raise ValueError("invalid QUBO bits")
    return np.rint(qubo.converter.interpret(bits)).astype(int)
