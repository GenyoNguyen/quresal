from dataclasses import replace

import pytest

import quresal._baseline_qaoa as adapter
from quresal.baselines import (
    BaselineConfig,
    _summarize,
    solve_baseline,
    validate_baseline_result,
)
from quresal.qaoa import QaoaConfig, QaoaResult
from quresal.qubo import build_qubo
from quresal.selective_mckp import build_selective_mckp_model


def controlled(data, monkeypatch, decisions, *, timed_out=False, source="final"):
    q = build_qubo(build_selective_mckp_model(data))
    counts = {}
    for decision, count in decisions:
        vector = list(decision) + [0] * (q.number_of_variables - len(decision))
        counts["".join(str(b) for b in vector[::-1])] = count
    mean = (
        sum(q.energy([int(x) for x in k[::-1]]) * v for k, v in counts.items())
        / sum(counts.values())
        if counts
        else None
    )
    result = QaoaResult(
        counts,
        (0.1, 0.2) if counts else None,
        mean,
        timed_out,
        source if counts else None,
        {},
    )
    monkeypatch.setattr(adapter, "solve_qaoa", lambda *a, **kw: result)
    return counts


def quantum(data, counts):
    shots = max(1, sum(counts.values()))
    return solve_baseline(
        data,
        "qaoa",
        config=BaselineConfig(qaoa=QaoaConfig(shots=shots, final_shots=shots)),
    )


def test_population_selection_and_all_shot_metrics(baseline_data, monkeypatch):
    counts = controlled(
        baseline_data,
        monkeypatch,
        [([0, 0, 1, 0, 1, 0], 2), ([1, 0, 0, 1, 0, 0], 1), ([0, 1, 0, 0, 1, 0], 1)],
    )
    q = quantum(baseline_data, counts)
    assert q.choices == (2, 1) and q.profit == 10 and q.total_cost == 4
    assert q.status == "feasible" and not q.proven_optimal
    raw = q.metadata["qaoa"]
    assert raw["counts"] == counts and raw["feasibility_rate"] == 0.75
    exact = solve_baseline(baseline_data, "highs")
    metrics = _summarize(baseline_data, BaselineConfig(), [exact, q]).metrics["qaoa"]
    assert metrics["sample_optimal_success_rate"] == 0.5
    assert metrics["sample_rate_denominator"] == 4
    validate_baseline_result(baseline_data, q)


@pytest.mark.parametrize(
    "timeout,decisions,feasible,status",
    [
        (False, [([0, 1, 0, 0, 1, 0], 1)], False, "infeasible"),
        (True, [([0, 0, 1, 0, 1, 0], 1)], True, "timeout"),
        (True, [([0, 1, 0, 0, 1, 0], 1)], False, "timeout"),
        (True, [], False, "timeout"),
    ],
)
def test_population_status(
    baseline_data, monkeypatch, timeout, decisions, feasible, status
):
    counts = controlled(
        baseline_data,
        monkeypatch,
        decisions,
        timed_out=timeout,
        source="optimization_partial" if timeout else "final",
    )
    result = quantum(baseline_data, counts)
    assert result.status == status and result.feasible is feasible
    assert (result.profit is not None) is feasible
    assert result.solution_source == ("solver" if decisions else None)


def test_invalid_samples_and_error_precedence(baseline_data, monkeypatch):
    monkeypatch.setattr(
        adapter,
        "solve_qaoa",
        lambda *a, **kw: QaoaResult(
            {"broken": 1}, (0, 0), 0, True, "optimization_partial"
        ),
    )
    result = solve_baseline(baseline_data, "qaoa")
    assert result.status == "error" and result.profit is None


def test_no_reference_and_zero_reference(baseline_data, monkeypatch):
    counts = controlled(baseline_data, monkeypatch, [([1, 0, 0, 1, 0, 0], 2)])
    q = quantum(baseline_data, counts)
    m = _summarize(baseline_data, BaselineConfig(), [q]).metrics["qaoa"]
    assert m["sample_optimal_success_rate"] is None
    data = replace(baseline_data, items=(((0, 0), (0, 1)), ((0, 0), (0, 1))))
    counts = controlled(data, monkeypatch, [([1, 0, 0, 1, 0, 0], 2)])
    q = quantum(data, counts)
    m = _summarize(data, BaselineConfig(), [solve_baseline(data, "highs"), q]).metrics[
        "qaoa"
    ]
    assert m["sample_optimal_success_rate"] == 1


def test_candidate_metadata_tampering(baseline_data, monkeypatch):
    counts = controlled(baseline_data, monkeypatch, [([0, 0, 1, 0, 1, 0], 1)])
    q = quantum(baseline_data, counts)
    q.metadata["qaoa"]["raw_profit"] = 999
    with pytest.raises(ValueError):
        validate_baseline_result(baseline_data, q)


def test_reject_wrong_population_shots(baseline_data, monkeypatch):
    controlled(baseline_data, monkeypatch, [([0, 0, 1, 0, 1, 0], 1)])
    result = solve_baseline(baseline_data, "qaoa")
    assert result.status == "error"


@pytest.mark.parametrize(
    "key,value",
    [
        ("raw_bits", [False, False, True, False, True, False, False, False, False]),
        ("selected_options_by_group", [[2], [True]]),
        ("actual_shots", True),
        ("feasible_shots", True),
        ("mean_energy", -999),
        ("scale", 999),
        ("offset", 999),
    ],
)
def test_reject_tampered_population(baseline_data, monkeypatch, key, value):
    counts = controlled(baseline_data, monkeypatch, [([0, 0, 1, 0, 1, 0], 1)])
    q = quantum(baseline_data, counts)
    q.metadata["qaoa"][key] = value
    with pytest.raises(ValueError):
        validate_baseline_result(baseline_data, q)


def test_reject_float_valid_profit(baseline_data, monkeypatch):
    counts = controlled(baseline_data, monkeypatch, [([0, 0, 1, 0, 1, 0], 1)])
    q = quantum(baseline_data, counts)
    with pytest.raises(ValueError):
        validate_baseline_result(baseline_data, replace(q, profit=10.0))


@pytest.mark.parametrize(
    "items,decisions,expected",
    [
        ((((5, 1), (5, 2)),), [([0, 1, 0], 1), ([0, 0, 1], 9)], (1,)),
        ((((5, 1), (5, 1)),), [([0, 1, 0], 9), ([0, 0, 1], 1)], (2,)),
        ((((5, 1), (5, 1)),), [([0, 1, 0, 1, 1, 0], 1), ([0, 0, 1, 0, 0, 0], 9)], (1,)),
    ],
)
def test_candidate_tie_priority(baseline_data, monkeypatch, items, decisions, expected):
    data = replace(baseline_data, N=1, items=items)
    counts = controlled(data, monkeypatch, decisions)
    q = quantum(data, counts)
    assert q.choices == expected


@pytest.mark.parametrize("stage", ["model", "qubo", "ising", "return", "validation"])
def test_deadline_stages(baseline_data, monkeypatch, stage):
    from types import SimpleNamespace

    import quresal._baseline_types as types

    counts = controlled(baseline_data, monkeypatch, [([0, 0, 1, 0, 1, 0], 1)])
    clock = [0.0]
    import quresal.baselines as baselines

    fake_time = SimpleNamespace(perf_counter=lambda: clock[0])
    monkeypatch.setattr(adapter, "time", fake_time)
    monkeypatch.setattr(baselines, "time", fake_time)
    functions = dict(
        model="build_selective_mckp_model",
        qubo="build_qubo",
        ising="build_ising",
        return_="solve_qaoa",
    )
    if stage == "validation":
        target, name = types, "validate_baseline_result"
    else:
        target, name = adapter, functions.get(stage, "solve_qaoa")
    original = getattr(target, name)

    def expire(*a, **kw):
        result = original(*a, **kw)
        clock[0] = 1000.0
        return result

    monkeypatch.setattr(target, name, expire)
    result = quantum(baseline_data, counts)
    assert result.status == "timeout"
    assert result.metadata["deadline_exceeded"]
    assert result.feasible is (stage in ("return", "validation"))


def test_backend_timeout_exception_is_execution_error(baseline_data, monkeypatch):
    def fail(*a, **kw):
        raise TimeoutError("backend failed independently of method deadline")

    monkeypatch.setattr(adapter, "solve_qaoa", fail)
    result = solve_baseline(baseline_data, "qaoa")
    assert result.status == "error" and result.metadata["error"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("actual_shots", False),
        ("feasibility_rate", 0),
        ("samples", [{}]),
        ("mean_energy", 0),
        ("sampled_parameters", [0, 0]),
    ],
)
def test_empty_population_metadata(baseline_data, monkeypatch, field, value):
    counts = controlled(baseline_data, monkeypatch, [], timed_out=True, source=None)
    result = quantum(baseline_data, counts)
    result.metadata["qaoa"][field] = value
    with pytest.raises(ValueError):
        validate_baseline_result(baseline_data, result)
