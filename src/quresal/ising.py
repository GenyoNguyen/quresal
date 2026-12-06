"""Validated diagonal Ising Hamiltonians and full-matrix QUBO conversion."""

import math
from dataclasses import dataclass

import numpy as np
from qiskit.quantum_info import SparsePauliOp

from .qubo import QuboModel


def finite(value):
    """Accept finite Python numeric scalars, excluding Boolean values."""
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class IsingHamiltonian:
    operator: SparsePauliOp
    offset: float
    scale: float
    variable_names: tuple[str, ...]

    def __post_init__(self):
        op = self.operator
        if (
            not isinstance(op, SparsePauliOp)
            or op.num_qubits < 1
            or np.any(op.paulis.x)
            or np.any(op.paulis.phase)
            or op.coeffs.dtype == object
            or not np.isfinite(op.coeffs).all()
            or np.any(op.coeffs.imag)
            or not finite(self.offset)
            or not finite(self.scale)
            or self.scale <= 0
            or not isinstance(self.variable_names, tuple)
            or len(self.variable_names) != op.num_qubits
            or any(not isinstance(n, str) or not n for n in self.variable_names)
            or len(set(self.variable_names)) != len(self.variable_names)
        ):
            raise ValueError("invalid diagonal Ising Hamiltonian")

    def energy(self, bits):
        bits = np.asarray(bits)
        if bits.shape != (self.operator.num_qubits,) or not np.isin(bits, (0, 1)).all():
            raise ValueError("invalid Ising bits")
        parity = (self.operator.paulis.z.astype(np.int64) @ bits.astype(np.int64)) % 2
        value = self.offset + self.scale * np.dot(
            self.operator.coeffs.real, 1 - 2 * parity
        )
        if not np.isfinite(value):
            raise ValueError("nonfinite Ising energy")
        return float(value)


def build_ising(qubo: QuboModel) -> IsingHamiltonian:
    """Use x=(1-Z)/2, preserving both QUBO triangles and the constant."""
    if not isinstance(qubo, QuboModel):
        raise ValueError("qubo must be QuboModel")
    linear, matrix = np.asarray(qubo.linear), np.asarray(qubo.quadratic)
    if linear.ndim != 1 or not np.isrealobj(linear) or not np.isrealobj(matrix):
        raise ValueError("invalid QUBO coefficients/shapes")
    try:
        linear, matrix = linear.astype(float), matrix.astype(float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("invalid QUBO coefficients") from exc
    n = len(linear)
    if (
        n < 1
        or linear.shape != (n,)
        or matrix.shape != (n, n)
        or not np.isrealobj(linear)
        or not np.isrealobj(matrix)
        or not np.isfinite(linear).all()
        or not np.isfinite(matrix).all()
        or not finite(qubo.constant)
    ):
        raise ValueError("invalid QUBO coefficients/shapes")
    a = linear + np.diag(matrix)
    pairs = np.triu(matrix + matrix.T, 1)
    fields = -a / 2 - (pairs.sum(axis=0) + pairs.sum(axis=1)) / 4
    offset = float(qubo.constant + a.sum() / 2 + pairs.sum() / 4)
    terms = [("Z", [i], float(h)) for i, h in enumerate(fields) if h]
    terms += [
        ("ZZ", [i, j], float(pairs[i, j] / 4))
        for i in range(n)
        for j in range(i + 1, n)
        if pairs[i, j]
    ]
    scale = max([1.0] + [abs(c) for _, _, c in terms])
    if not terms:
        terms = [("I", [0], 0.0)]
    op = SparsePauliOp.from_sparse_list(
        [(pauli, indices, coeff / scale) for pauli, indices, coeff in terms],
        num_qubits=n,
    )
    return IsingHamiltonian(op, offset, scale, qubo.variable_names)
