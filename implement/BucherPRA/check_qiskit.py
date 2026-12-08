"""Compare a tiny integer IF-QAOA circuit with FastQAOA's exact masked diagonal."""

from pathlib import Path
import sys

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, __version__ as qiskit_version
from qiskit.quantum_info import Statevector
from qiskit.synthesis.qft import synth_qft_full


UPSTREAM = Path(__file__).resolve().parent / ".deps" / "fast-qaoa-c"
# The notebook's helper imports circuit_lengths as a top-level module.
sys.path[:0] = [str(UPSTREAM), str(UPSTREAM / "notebooks")]

from fastqaoa import qaoa
from problems import IntegerKnapsack
from qiskit_circuits import (
    optimal_bipartite_edge_coloring,
    qpe_cost_part,
    qpe_layer,
    qpe_phase_part,
)


def exact_integer_layer(
    problem: IntegerKnapsack, precision: int, gamma: float, beta: float,
) -> QuantumCircuit:
    """Compute signed load - capacity - 1, apply the phase, and uncompute."""
    decision = QuantumRegister(problem.n_qubits, "x")
    phase = QuantumRegister(precision, "qpe")
    scale = 2 * np.pi / (1 << precision)
    if not (
        problem.max_capacity + 1 <= 1 << (precision - 1)
        and sum(problem.weights) - problem.max_capacity - 1 < 1 << (precision - 1)
    ):
        raise ValueError("the phase register cannot represent the signed load exactly")

    encode = QuantumCircuit(decision, phase)
    encode.h(phase)
    coloring = optimal_bipartite_edge_coloring(problem.n_qubits, precision)
    qpe_phase_part(
        encode, decision, phase, coloring,
        [weight * scale for weight in problem.weights],
        -(problem.max_capacity + 1) * scale,
    )
    encode.compose(synth_qft_full(precision, do_swaps=True, inverse=True), phase, inplace=True)

    layer = QuantumCircuit(decision, phase)
    layer.compose(encode, inplace=True)
    # For integer loads, the sign bit is 1 exactly when load <= capacity.
    qpe_cost_part(layer, decision, phase, [], problem.costs, gamma)
    layer.compose(encode.inverse(), inplace=True)
    layer.rx(-2 * beta, decision)
    return layer


def errors(
    layer: QuantumCircuit, masked_cost: np.ndarray, gamma: float, beta: float,
) -> tuple[float, float]:
    decision_width = len(masked_cost).bit_length() - 1
    decision_size = len(masked_cost)
    full_size = 1 << layer.num_qubits
    mixer = QuantumCircuit(decision_width)
    mixer.rx(-2 * beta, range(decision_width))
    amplitude_errors, leakages = [], []
    for basis, energy in enumerate(masked_cost):
        ideal = Statevector.from_int(basis, decision_size).evolve(mixer).data
        expected = np.zeros(full_size, dtype=complex)
        expected[:decision_size] = ideal * np.exp(1j * gamma * energy)
        actual = Statevector.from_int(basis, full_size).evolve(layer).data
        amplitude_errors.append(np.max(np.abs(actual - expected)))
        ancilla_other = actual[decision_size:]
        leakages.append(np.vdot(ancilla_other, ancilla_other).real)
    return max(amplitude_errors), max(leakages)


def main() -> None:
    problem = IntegerKnapsack(id=0, n_qubits=3, max_capacity=3, weights=[1, 2, 2], costs=[2, 5, 6])
    precision, gamma, beta = 4, 0.37, 0.21
    masked = problem.masked_cost()
    masked_cost = masked.to_numpy()
    upstream = qpe_layer(problem, precision).assign_parameters({"g": gamma, "b": beta})
    exact = exact_integer_layer(problem, precision, gamma, beta)
    print(f"Qiskit {qiskit_version} | {problem.n_qubits} decision qubits, {precision} QPE qubits | 8 inputs")
    print(f"{'Circuit':<26} {'Max amplitude error':>20} {'Max ancilla leakage':>21}")
    upstream_errors = errors(upstream, masked_cost, gamma, beta)
    exact_errors = errors(exact, masked_cost, gamma, beta)
    for name, (amplitude, leakage) in (("Upstream qpe_layer", upstream_errors), ("Exact integer QPE", exact_errors)):
        print(f"{name:<26} {amplitude:>20.6g} {leakage:>21.6g}")

    prepare = QuantumCircuit(exact.num_qubits)
    prepare.h(range(problem.n_qubits))
    circuit_state = Statevector.from_instruction(prepare.compose(exact)).data
    # FastQAOA's C mixer implements RX(+2*beta); this circuit uses RX(-2*beta).
    native = qaoa(masked, [-beta], [gamma]).to_numpy()
    expected = np.zeros_like(circuit_state)
    expected[: len(native)] = native
    native_error = np.max(np.abs(circuit_state - expected))
    print(f"Exact integer QPE vs. native FastQAOA on |+>: {native_error:.6g}")
    native_tolerance = max(1e-12, 32 * np.finfo(native.real.dtype).eps)
    if max(exact_errors) > 1e-12 or native_error > native_tolerance:
        raise RuntimeError("the integer QPE layer does not match the exact masked phase")


if __name__ == "__main__":
    main()
