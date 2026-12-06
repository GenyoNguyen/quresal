from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp

from quresal.ising import IsingHamiltonian, build_ising
from quresal.qubo import build_qubo
from quresal.selective_mckp import build_selective_mckp_model


def test_full_matrix_energy_all_assignments(baseline_data):
    qubo = build_qubo(build_selective_mckp_model(baseline_data))
    qubo = replace(
        qubo,
        linear=np.array([-1, 2]),
        quadratic=np.array([[2, 3], [7, -4]]),
        constant=5,
        variable_names=("a", "b"),
    )
    h = build_ising(qubo)
    assert h.offset == 7 and h.scale == 3
    for bits, expected in [([0, 0], 5), ([1, 0], 6), ([0, 1], 3), ([1, 1], 14)]:
        assert h.energy(bits) == pytest.approx(expected, abs=1e-10, rel=1e-12)


def test_mapper_slack_and_shortcuts(baseline_data):
    for data in (
        baseline_data,
        replace(baseline_data, items=(((2, 1), (3, 1)), ((4, 1), (1, 1))), B=1),
    ):
        q = build_qubo(build_selective_mckp_model(data))
        h = build_ising(q)
        assert h.variable_names == q.variable_names
        assert h.operator.num_qubits == q.number_of_variables <= 10
        for bits in product((0, 1), repeat=q.number_of_variables):
            assert h.energy(bits) == pytest.approx(
                q.energy(np.array(bits)), abs=1e-10, rel=1e-12
            )


@pytest.mark.parametrize(
    "operator,offset,scale,names",
    [
        (SparsePauliOp("X"), 0, 1, ("a",)),
        (SparsePauliOp("Z", coeffs=[float("nan")]), 0, 1, ("a",)),
        (SparsePauliOp("Z", coeffs=[1j]), 0, 1, ("a",)),
        (SparsePauliOp("Z", coeffs=[Parameter("theta")]), 0, 1, ("a",)),
        (SparsePauliOp("Z"), float("inf"), 1, ("a",)),
        (SparsePauliOp("Z"), 0, 0, ("a",)),
        (SparsePauliOp("Z"), 0, True, ("a",)),
        (SparsePauliOp("ZZ"), 0, 1, ("a", "a")),
        (SparsePauliOp("ZZ"), 0, 1, ("a",)),
    ],
)
def test_invalid_hamiltonian(operator, offset, scale, names):
    with pytest.raises(ValueError):
        IsingHamiltonian(operator, offset, scale, names)


def test_constant_width_and_bits():
    h = IsingHamiltonian(SparsePauliOp("III", coeffs=[0]), 5, 1, ("a", "b", "c"))
    assert h.energy([1, 0, 0]) == 5 and h.operator.num_qubits == 3
    for bits in ([0, 0], [0, 0, 2], [0, float("nan"), 0]):
        with pytest.raises(ValueError, match="bits"):
            h.energy(bits)


def test_mutated_pauli_phases_are_rejected():
    # SparsePauliOp stores Pauli signs in coefficients. Direct phase mutation
    # breaks that canonical convention, which both parity evaluation and Qiskit
    # circuit synthesis rely on. Ordinary signed input remains supported.
    signed = IsingHamiltonian(SparsePauliOp("-Z"), 0, 1, ("a",))
    assert signed.energy([0]) == -1
    for phase in (1, 2, 3):
        op = SparsePauliOp("Z")
        op.paulis.phase = phase
        with pytest.raises(ValueError, match="diagonal"):
            IsingHamiltonian(op, 0, 1, ("a",))


def test_invalid_qubo_shapes(baseline_data):
    q = build_qubo(build_selective_mckp_model(baseline_data))
    with pytest.raises(ValueError):
        build_ising(replace(q, quadratic=np.zeros((1, 1))))


def test_build_constant_hamiltonian(baseline_data):
    q = build_qubo(build_selective_mckp_model(baseline_data))
    h = build_ising(
        replace(
            q,
            linear=np.zeros(2),
            quadratic=np.zeros((2, 2)),
            constant=9,
            variable_names=("a", "b"),
        )
    )
    assert h.scale == 1 and h.energy([0, 1]) == 9


@pytest.mark.parametrize(
    "linear,matrix",
    [
        (np.array(1), np.zeros((1, 1))),
        (np.array(["invalid"]), np.zeros((1, 1))),
        (np.array([None]), np.zeros((1, 1))),
    ],
)
def test_invalid_qubo_container_values(baseline_data, linear, matrix):
    q = build_qubo(build_selective_mckp_model(baseline_data))
    with pytest.raises(ValueError, match="QUBO"):
        build_ising(replace(q, linear=linear, quadratic=matrix, variable_names=("a",)))


def test_integer_matrix_does_not_overflow(baseline_data):
    q = build_qubo(build_selective_mckp_model(baseline_data))
    large = 2**62
    q = replace(
        q,
        linear=np.zeros(2),
        quadratic=np.array([[0, large], [large, 0]]),
        constant=0,
        variable_names=("a", "b"),
    )
    assert build_ising(q).energy([1, 1]) == float(2 * large)
