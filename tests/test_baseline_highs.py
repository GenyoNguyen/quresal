from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import highspy
import pytest

from quresal import _baseline_highs as adapter
from quresal.baselines import BaselineConfig, solve_baseline, validate_baseline_result
from quresal.selective_mckp import load_selective_mckp_data


def independent_optimum(data):
    best = 0
    for choices in product(range(data.M + 1), repeat=data.N):
        pairs = [
            (0, 0) if j == 0 else data.items[i][j - 1] for i, j in enumerate(choices)
        ]
        if sum(c for _, c in pairs) <= data.B:
            best = max(best, sum(p for p, _ in pairs))
    return best


@pytest.mark.parametrize(
    "items,budget",
    [
        ((((8, 4), (3, 1)), ((7, 3), (2, 2))), 4),
        ((((8, 4), (3, 2)), ((7, 3), (2, 2))), 1),
        ((((5, 0), (0, 0)), ((7, 2), (0, 0))), 1),
        ((((0, 0), (0, 1)), ((0, 0), (0, 2))), 1),
        ((((5, 1), (5, 1)), ((5, 1), (5, 1))), 1),
    ],
)
def test_exact_matches_enumeration(baseline_data, items, budget):
    data = replace(baseline_data, items=items, B=budget)
    result = solve_baseline(data, "highs")
    validate_baseline_result(data, result)
    assert result.profit == independent_optimum(data)
    assert result.status == "optimal" and result.proven_optimal
    assert result.metadata["config"]["native_threads"] == 1
    assert result.metadata["native"]["mip_gap"] == 0


def test_saved_sample_exact():
    data = load_selective_mckp_data(Path("data/selective_mckp_4x2.json"))
    result = solve_baseline(data, "highs")
    assert result.profit == independent_optimum(data) == 34


def fake_solver(
    monkeypatch,
    values,
    *,
    status=highspy.HighsModelStatus.kOptimal,
    valid=True,
    bound=10,
    primal=True,
    run_error=False,
):
    class Fake:
        def __init__(self):
            self.real = highspy.Highs()

        def __getattr__(self, name):
            return getattr(self.real, name)

        def run(self):
            return highspy.HighsStatus.kError if run_error else highspy.HighsStatus.kOk

        def getInfo(self):
            return SimpleNamespace(
                valid=True,
                primal_solution_status=2 if primal else 0,
                mip_dual_bound=bound,
                mip_gap=0,
                objective_function_value=10,
            )

        def getSolution(self):
            return SimpleNamespace(value_valid=valid, col_value=values)

        def getModelStatus(self):
            return status

    monkeypatch.setattr(adapter, "_new_highs", Fake)


@pytest.mark.parametrize(
    "values",
    [
        [0.4, 0.6, 1, 0],
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        [float("nan"), 0, 1, 0],
        [0, 1, 1],
        [0, 1, 2, 0],
    ],
)
def test_incumbent_validation(baseline_data, monkeypatch, values):
    fake_solver(monkeypatch, values)
    result = solve_baseline(baseline_data, "highs")
    assert result.status == "error"
    assert result.choices is result.profit is result.total_cost is None
    assert not result.feasible and not result.proven_optimal


def test_certificate_and_timeout_status(baseline_data, monkeypatch):
    fake_solver(monkeypatch, [0, 1, 1, 0], bound=12)
    result = solve_baseline(baseline_data, "highs")
    assert result.status == "feasible" and not result.proven_optimal
    for valid in (True, False):
        fake_solver(
            monkeypatch,
            [0, 1, 1, 0],
            valid=valid,
            status=highspy.HighsModelStatus.kTimeLimit,
        )
        result = solve_baseline(baseline_data, "highs")
        assert result.status == "timeout" and not result.proven_optimal
        assert result.solution_source == ("solver" if valid else "all_skip_fallback")
        assert result.profit == (10 if valid else 0)
        validate_baseline_result(baseline_data, result)
    fake_solver(monkeypatch, [], status=highspy.HighsModelStatus.kInfeasible)
    assert solve_baseline(baseline_data, "highs").status == "error"
    fake_solver(monkeypatch, [], run_error=True)
    assert solve_baseline(baseline_data, "highs").status == "error"


def test_expired_global_deadline(baseline_data):
    result = solve_baseline(
        baseline_data, "highs", config=BaselineConfig(time_limit_s=1e-15)
    )
    assert result.status == "timeout" and result.solution_source == "all_skip_fallback"
