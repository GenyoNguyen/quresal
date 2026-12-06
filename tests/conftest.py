import pytest

from quresal.selective_mckp import SelectiveMckpData


@pytest.fixture
def baseline_data():
    return SelectiveMckpData(
        2, 2, 4, (((8, 4), (3, 1)), ((7, 3), (2, 2))), "uncorrelated", 0.5, 7, "0.1.0"
    )


@pytest.fixture
def qubo_result(monkeypatch):
    """Create controlled shared results for renderer/metric tests, without annealing."""
    import numpy as np

    import quresal._baseline_qubo as adapter
    from quresal.baselines import BaselineConfig, solve_baseline
    from quresal.qubo import QuboResult

    def make(data, decision):
        def solve(qubo, **kwargs):
            bits = np.zeros(qubo.number_of_variables, dtype=np.int8)
            for i in range(data.N):
                for j in range(data.M + 1):
                    bits[qubo.variable_names.index(f"choice_{i}_{j}")] = decision[
                        i * (data.M + 1) + j
                    ]
            return QuboResult(bits, qubo.energy(bits), sweeps_completed=0)

        with monkeypatch.context() as patch:
            patch.setattr(adapter, "solve_qubo", solve)
            return solve_baseline(data, "qubo", config=BaselineConfig(qubo_sweeps=0))

    return make
