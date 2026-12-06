import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from qiskit_addon_opt_mapper.exceptions import OptimizationError

import quresal.baselines as b
from quresal.qubo import QuboResult


@pytest.fixture
def adapter():
    import quresal._baseline_qubo as module

    return module


@pytest.mark.parametrize(
    "field,value",
    [("qubo_reads", x) for x in (0, -1, True, 1.5, "2")]
    + [("qubo_sweeps", x) for x in (-1, True, 1.5, "2")],
)
def test_work_count_validation(field, value):
    with pytest.raises(ValueError, match=field):
        b.BaselineConfig(**{field: value})


def controlled(adapter, monkeypatch, decision, *, timed_out=False):
    calls = []

    def solve(qubo, *, reads, sweeps, seed, deadline):
        calls.append((qubo.converter.penalty, reads, sweeps, seed, deadline))
        bits = np.zeros(qubo.number_of_variables, dtype=np.int8)
        for i in range(2):
            for j in range(3):
                bits[qubo.variable_names.index(f"choice_{i}_{j}")] = decision[i * 3 + j]
        return QuboResult(bits, 123.0, timed_out, 0)

    monkeypatch.setattr(adapter, "solve_qubo", solve)
    return calls


@pytest.mark.parametrize(
    "decision,feasible,profit,cost,selected,invalid",
    [
        ([0, 0, 1, 0, 1, 0], True, 10, 4, [[2], [1]], []),
        ([1, 0, 0, 1, 0, 0], True, 0, 0, [[0], [0]], []),
        ([0, 0, 0, 1, 0, 0], False, 0, 0, [[], [0]], [0]),
        ([1, 1, 0, 1, 0, 0], False, 8, 4, [[0, 1], [0]], [0]),
        ([0, 1, 1, 1, 0, 0], False, 11, 5, [[1, 2], [0]], [0]),
        ([0, 1, 0, 0, 1, 0], False, 15, 7, [[1], [1]], []),
    ],
)
def test_candidate_accounting(
    adapter,
    baseline_data,
    monkeypatch,
    decision,
    feasible,
    profit,
    cost,
    selected,
    invalid,
):
    calls = controlled(adapter, monkeypatch, decision)
    config = b.BaselineConfig(qubo_reads=4, qubo_sweeps=6, solver_seed=3)
    result = b.solve_baseline(baseline_data, "qubo", config=config)
    assert calls[0][:4] == (20.0, 4, 6, 3)
    assert result.status == ("feasible" if feasible else "infeasible")
    assert result.feasible is feasible and result.proven_optimal is False
    assert result.solution_source == "solver"
    assert result.profit == (profit if feasible else None)
    assert result.total_cost == (cost if feasible else None)
    assert result.choices == (tuple(row[0] for row in selected) if feasible else None)
    raw = result.metadata["qubo"]
    assert raw["backend"] == "simulated_annealing"
    assert raw["allocation_bits"] == decision
    assert raw["selected_options_by_group"] == selected
    assert raw["raw_profit"] == profit and raw["raw_total_cost"] == cost
    assert raw["invalid_groups"] == invalid
    assert raw["budget_excess"] == max(0, cost - 4)
    assert raw["sweeps_completed"] == 0
    assert raw["annealer_energy"] == 123.0
    # Slack is zero in this controlled candidate; expected energy is independent.
    expected = (
        -profit
        + 20 * sum((len(row) - 1) ** 2 for row in selected)
        + 20 * (cost - 4) ** 2
    )
    assert raw["energy"] == expected
    assert (
        len(raw["raw_bits"]) == len(raw["variable_names"]) == raw["qubo_variables"] == 9
    )
    assert raw["allocation_variables"] == 6
    assert result.metadata["source"]["implementation"] == "quresal.qubo.solve_qubo"
    assert "highs" not in result.metadata["versions"]
    assert all(
        result.metadata["timings"][key] >= 0
        for key in (
            "validation_s",
            "model_build_s",
            "qubo_build_s",
            "anneal_s",
            "decode_s",
            "postprocess_s",
        )
    )
    b.validate_baseline_result(baseline_data, result)
    json.dumps(result.to_dict(), allow_nan=False)


def test_fixed_default_across_datasets(adapter, baseline_data, monkeypatch):
    calls = controlled(adapter, monkeypatch, [1, 0, 0, 1, 0, 0])
    for data in (
        baseline_data,
        replace(baseline_data, items=(((800, 4), (300, 1)), ((700, 3), (200, 2)))),
    ):
        b.solve_baseline(data, "qubo")
    assert [call[0] for call in calls] == [20.0, 20.0]


@pytest.mark.parametrize(
    "stage,has_candidate",
    [
        ("validation", False),
        ("model", False),
        ("conversion", False),
        ("annealing", True),
        ("decode", True),
        ("result_validation", True),
    ],
)
def test_stage_deadlines(adapter, baseline_data, monkeypatch, stage, has_candidate):
    clock = [0.0]
    fake = SimpleNamespace(perf_counter=lambda: clock[0])
    monkeypatch.setattr(b, "time", fake)
    monkeypatch.setattr(adapter, "time", fake)
    controlled(adapter, monkeypatch, [0, 0, 1, 0, 1, 0])
    targets = {
        "validation": (b, "validate_data"),
        "model": (adapter, "build_selective_mckp_model"),
        "conversion": (adapter, "build_qubo"),
        "annealing": (adapter, "solve_qubo"),
        "decode": (adapter, "interpret_allocation"),
        "result_validation": (adapter, "validate_baseline_result"),
    }
    target, name = targets[stage]
    original = getattr(target, name)

    def expire(*args, **kwargs):
        value = original(*args, **kwargs)
        clock[0] = 2.0
        return value

    monkeypatch.setattr(target, name, expire)
    result = b.solve_baseline(
        baseline_data, "qubo", config=b.BaselineConfig(time_limit_s=1)
    )
    assert result.status == "timeout" and result.wall_time_s == 2.0
    assert result.metadata["deadline_exceeded"]
    assert result.proven_optimal is False
    assert (result.metadata["qubo"]["raw_bits"] is not None) is has_candidate
    assert result.feasible is has_candidate
    assert result.solution_source == ("solver" if has_candidate else None)
    b.validate_baseline_result(baseline_data, result)


def test_timeout_keeps_infeasible_candidate(adapter, baseline_data, monkeypatch):
    controlled(adapter, monkeypatch, [0, 1, 0, 0, 1, 0], timed_out=True)
    result = b.solve_baseline(baseline_data, "qubo")
    assert result.status == "timeout" and not result.feasible
    assert result.profit is None and result.choices is None
    assert result.metadata["qubo"]["raw_profit"] == 15
    b.validate_baseline_result(baseline_data, result)


@pytest.mark.parametrize(
    "bits",
    [
        np.array([]),
        np.zeros((3, 3)),
        np.full(9, 0.5),
        np.full(9, 2),
        np.full(9, np.nan),
    ],
)
def test_malformed_solver_vector(adapter, baseline_data, monkeypatch, bits):
    monkeypatch.setattr(adapter, "solve_qubo", lambda *a, **kw: QuboResult(bits, 0))
    result = b.solve_baseline(baseline_data, "qubo")
    assert result.status == "error" and result.metadata["error"]
    assert not result.feasible and result.choices is None


@pytest.mark.parametrize(
    "where", ["conversion", "coefficients", "energy", "interpretation"]
)
def test_execution_errors(adapter, baseline_data, monkeypatch, where):
    controlled(adapter, monkeypatch, [1, 0, 0, 1, 0, 0])

    def fail(*args, **kwargs):
        raise OptimizationError("controlled mapper failure")

    if where == "conversion":
        monkeypatch.setattr(adapter, "build_qubo", fail)
    elif where == "interpretation":
        monkeypatch.setattr(adapter, "interpret_allocation", fail)
    elif where == "energy":
        monkeypatch.setattr(
            adapter,
            "solve_qubo",
            lambda q, **kw: QuboResult(np.zeros(q.number_of_variables), float("nan")),
        )
    else:
        original = adapter.build_qubo
        monkeypatch.setattr(
            adapter,
            "build_qubo",
            lambda model: replace(original(model), constant=float("inf")),
        )
    result = b.solve_baseline(baseline_data, "qubo")
    assert result.status == "error" and result.metadata["error"]
    assert result.solution_source is None and result.profit is None
    json.dumps(result.to_dict(), allow_nan=False)


def test_error_outranks_timeout(adapter, baseline_data, monkeypatch):
    clock = [0.0]
    fake = SimpleNamespace(perf_counter=lambda: clock[0])
    monkeypatch.setattr(b, "time", fake)
    monkeypatch.setattr(adapter, "time", fake)

    def fail(*args, **kwargs):
        clock[0] = 2.0
        raise OptimizationError("late failure")

    monkeypatch.setattr(adapter, "build_qubo", fail)
    result = b.solve_baseline(
        baseline_data, "qubo", config=b.BaselineConfig(time_limit_s=1)
    )
    assert result.status == "error" and result.metadata["deadline_exceeded"]


def test_result_validator_rejects_inconsistent_raw_metadata(
    adapter, baseline_data, monkeypatch
):
    controlled(adapter, monkeypatch, [0, 1, 0, 0, 1, 0])
    result = b.solve_baseline(baseline_data, "qubo")
    for key, value in (
        ("raw_profit", 16),
        ("raw_total_cost", 4),
        ("invalid_groups", [0]),
        ("budget_excess", 0),
        ("allocation_bits", [1]),
        ("selected_options_by_group", [[0], [1]]),
        ("raw_bits", [0]),
        ("energy", float("nan")),
    ):
        meta = copy.deepcopy(result.metadata)
        meta["qubo"][key] = value
        with pytest.raises(ValueError):
            b.validate_baseline_result(baseline_data, replace(result, metadata=meta))
    for change in (
        {"proven_optimal": True},
        {"status": "optimal"},
        {"status": "feasible"},
        {"profit": 15},
        {"solution_source": "all_skip_fallback"},
    ):
        with pytest.raises(ValueError):
            b.validate_baseline_result(baseline_data, replace(result, **change))


def test_comparison_uses_only_feasible_candidates(adapter, baseline_data, monkeypatch):
    controlled(adapter, monkeypatch, [0, 1, 0, 0, 1, 0])
    exact = b.solve_baseline(baseline_data, "highs")
    invalid = b.solve_baseline(baseline_data, "qubo")
    summary = b._summarize(baseline_data, b.BaselineConfig(), [exact, invalid])
    assert summary.metrics["qubo"] == dict(
        resource_utilization=None,
        gap_absolute=None,
        gap_percent=None,
        gap_reason="invalid_candidate",
    )
    controlled(adapter, monkeypatch, [0, 0, 1, 0, 1, 0])
    valid = b.solve_baseline(baseline_data, "qubo")
    summary = b._summarize(baseline_data, b.BaselineConfig(), [exact, valid])
    assert summary.metrics["qubo"]["gap_absolute"] == 0
    assert summary.metrics["qubo"]["resource_utilization"] == 1
    assert not valid.proven_optimal


def test_metadata_rejects_noninteger_selection_indices(
    adapter, baseline_data, monkeypatch
):
    controlled(adapter, monkeypatch, [0, 0, 1, 0, 1, 0])
    result = b.solve_baseline(baseline_data, "qubo")
    for key, value in (
        ("selected_options_by_group", [[2], [True]]),
        ("deadline_exceeded", 1),
        ("seed", 2**31 - 1),
    ):
        meta = copy.deepcopy(result.metadata)
        if key == "deadline_exceeded":
            meta[key] = value
        else:
            meta["qubo"][key] = value
        with pytest.raises(ValueError):
            b.validate_baseline_result(baseline_data, replace(result, metadata=meta))


def test_annealing_expiry_without_candidate(adapter, baseline_data, monkeypatch):
    def expired(*args, **kwargs):
        raise TimeoutError("expired before initialization")

    monkeypatch.setattr(adapter, "solve_qubo", expired)
    result = b.solve_baseline(baseline_data, "qubo")
    assert result.status == "timeout" and result.solution_source is None
    assert result.metadata["qubo"]["raw_bits"] is None
    assert result.choices is None and not result.feasible


def test_qubo_does_not_use_native_metadata(adapter, baseline_data, monkeypatch):
    controlled(adapter, monkeypatch, [1, 0, 0, 1, 0, 0])

    def fail(*args, **kwargs):
        pytest.fail("QUBO must not use native solver attribution")

    monkeypatch.setattr(b, "result_metadata", fail)
    result = b.solve_baseline(baseline_data, "qubo")
    assert result.status == "feasible"
