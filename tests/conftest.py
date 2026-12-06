import pytest

from quresal.selective_mckp import SelectiveMckpData


@pytest.fixture
def baseline_data():
    return SelectiveMckpData(
        2, 2, 4, (((8, 4), (3, 1)), ((7, 3), (2, 2))), "uncorrelated", 0.5, 7, "0.1.0"
    )


@pytest.fixture
def qaoa_result(monkeypatch):
    """Make a complete one-shot controlled quantum result without simulation."""
    import numpy as np

    import quresal._baseline_qaoa as adapter
    from quresal.baselines import BaselineConfig, solve_baseline
    from quresal.qaoa import QaoaConfig, QaoaResult

    def make(data, decision):
        def solve(hamiltonian, **kwargs):
            bits = list(decision) + [0] * (
                hamiltonian.operator.num_qubits - len(decision)
            )
            label = "".join(str(b) for b in bits[::-1])
            return QaoaResult(
                {label: 1},
                (0.1, 0.2),
                hamiltonian.energy(np.array(bits)),
                False,
                "final",
                {},
            )

        with monkeypatch.context() as patch:
            patch.setattr(adapter, "solve_qaoa", solve)
            return solve_baseline(
                data,
                "qaoa",
                config=BaselineConfig(qaoa=QaoaConfig(shots=1, final_shots=1)),
            )

    return make
