import json
from dataclasses import FrozenInstanceError, replace

import pytest

from quresal.baselines import (
    BaselineConfig,
    BaselineResult,
    solve_baseline,
    validate_baseline_result,
)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (field, value)
        for field in ("partitions", "hld_iterations", "batch_jobs")
        for value in (0, -1, True, 1.5, "2")
    ]
    + [
        (field, value)
        for field in ("time_limit_s", "hld_lambda_max")
        for value in (0, -1, True, float("nan"), float("inf"))
    ]
    + [("hld_alpha", v) for v in (-1, 2, True, float("nan"), float("inf"))]
    + [("solver_seed", v) for v in (-1, True, 1.5, 2**31 - 1)],
)
def test_config_validation(field, value):
    with pytest.raises(ValueError, match=field):
        BaselineConfig(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("N", True),
        ("N", 3),
        ("M", 0),
        ("B", True),
        ("B", 2**53),
        ("seed", -1),
        ("f", float("nan")),
        ("correlation", "other"),
        ("items", (((True, 4), (3, 1)), ((7, 3), (2, 2)))),
        ("items", (((8, -1), (3, 1)), ((7, 3), (2, 2)))),
        ("items", (((2**52, 4), (2**52, 1)), ((7, 3), (2, 2)))),
    ],
)
def test_direct_data_validation(baseline_data, field, value):
    with pytest.raises(ValueError, match=field):
        solve_baseline(replace(baseline_data, **{field: value}), "highs")


def valid_result():
    return BaselineResult(
        "highs", "feasible", (2, 1), 10, 4, True, False, "solver", 0.01, {}
    )


def test_result_contract_and_serialization(baseline_data):
    result = valid_result()
    validate_baseline_result(baseline_data, result)
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["choices"] == [
        2,
        1,
    ]
    assert BaselineConfig().partitions == 2
    with pytest.raises(FrozenInstanceError):
        result.profit = 9
    for changes in (
        {"choices": (True, 1)},
        {"choices": (2,)},
        {"choices": (3, 1)},
        {"profit": 11},
        {"total_cost": 3},
        {"feasible": False},
        {"proven_optimal": True},
        {"solution_source": "unknown"},
        {"status": "unknown"},
        {"status": "infeasible"},
        {"wall_time_s": float("nan")},
    ):
        with pytest.raises(ValueError):
            validate_baseline_result(baseline_data, replace(result, **changes))
    error = replace(
        result,
        status="error",
        choices=None,
        profit=None,
        total_cost=None,
        feasible=False,
        solution_source=None,
    )
    validate_baseline_result(baseline_data, error)
    with pytest.raises(ValueError, match="method"):
        solve_baseline(baseline_data, "other")


def comparison_results(data, qaoa_result, reference_status="optimal", hld_profit=10):
    exact = replace(
        valid_result(),
        status=reference_status,
        proven_optimal=reference_status == "optimal",
        metadata={
            "native": {
                "status": "Optimal",
                "mip_dual_bound": 10,
                "solution_valid": True,
                "incumbent_available": True,
                "primal_solution_status": 2,
            }
        },
    )
    po = replace(
        valid_result(),
        method="partition_optimal",
        choices=(2, 2),
        profit=5,
        total_cost=3,
    )
    hld = (
        replace(valid_result(), method="hld")
        if hld_profit == 10
        else replace(
            valid_result(), method="hld", choices=(2, 0), profit=3, total_cost=1
        )
    )
    return {
        "highs": exact,
        "partition_optimal": po,
        "hld": hld,
        "qaoa": qaoa_result(data, [0, 0, 1, 0, 1, 0]),
    }


def test_comparison_metrics(baseline_data, monkeypatch, qaoa_result):
    import quresal.baselines as b

    results = comparison_results(baseline_data, qaoa_result)
    monkeypatch.setattr(b, "solve_baseline", lambda data, method, **kw: results[method])
    comparison = b.compare_baselines(baseline_data)
    assert isinstance(comparison, b.BaselineComparison)
    assert [r.method for r in comparison.results] == [
        "highs",
        "partition_optimal",
        "hld",
        "qaoa",
    ]
    assert comparison.metrics["partition_optimal"]["gap_percent"] == 50
    assert comparison.metrics["partition_optimal"]["resource_utilization"] == 0.75
    assert comparison.hld_vs_partition["gain_absolute"] == 5
    assert comparison.hld_vs_partition["gain_percent"] == 100
    json.dumps(comparison.to_dict(), allow_nan=False)


def test_uncertified_reference(baseline_data, monkeypatch, qaoa_result):
    import quresal.baselines as b

    results = comparison_results(baseline_data, qaoa_result, "timeout")
    monkeypatch.setattr(b, "solve_baseline", lambda data, method, **kw: results[method])
    comparison = b.compare_baselines(baseline_data)
    assert all(
        m["gap_percent"] is None
        and m["gap_absolute"] is None
        and m["gap_reason"] == "no_certified_reference"
        for m in comparison.metrics.values()
    )
    results["highs"] = replace(
        results["highs"],
        status="error",
        choices=None,
        profit=None,
        total_cost=None,
        feasible=False,
        solution_source=None,
    )
    assert (
        b.compare_baselines(baseline_data).metrics["highs"]["resource_utilization"]
        is None
    )


def test_zero_denominators(baseline_data, monkeypatch, qaoa_result):
    from quresal.baselines import compare_baselines

    data = replace(baseline_data, items=(((0, 0), (0, 1)), ((0, 1), (0, 2))))
    import quresal.baselines as b

    candidate = qaoa_result(data, [1, 0, 0, 1, 0, 0])
    original = b.solve_baseline
    monkeypatch.setattr(
        b,
        "solve_baseline",
        lambda data, method, **kw: (
            candidate if method == "qaoa" else original(data, method, **kw)
        ),
    )
    comparison = compare_baselines(data)
    assert comparison.results[0].proven_optimal
    assert all(
        m["gap_percent"] is None and m["gap_absolute"] == 0
        for m in comparison.metrics.values()
    )
    assert comparison.hld_vs_partition["gain_percent"] is None
    assert comparison.hld_vs_partition["gain_absolute"] == 0


def test_negative_hld_gain(baseline_data, monkeypatch, qaoa_result):
    import quresal.baselines as b

    results = comparison_results(baseline_data, qaoa_result, hld_profit=3)
    monkeypatch.setattr(b, "solve_baseline", lambda data, method, **kw: results[method])
    comparison = b.compare_baselines(baseline_data)
    assert comparison.hld_vs_partition["gain_absolute"] == -2
    assert comparison.hld_vs_partition["gain_percent"] == -40
    results["highs"] = replace(
        results["partition_optimal"],
        method="highs",
        status="optimal",
        proven_optimal=True,
        metadata={
            "native": {
                "status": "Optimal",
                "mip_dual_bound": 5,
                "solution_valid": True,
                "incumbent_available": True,
                "primal_solution_status": 2,
            }
        },
    )
    results["hld"] = replace(valid_result(), method="hld")
    with pytest.raises(ValueError, match="exceeds certified"):
        b.compare_baselines(baseline_data)


def test_final_validation_is_timed(baseline_data, monkeypatch):
    from types import SimpleNamespace

    import quresal.baselines as b
    from quresal import _baseline_highs as h
    from quresal._baseline_types import NativeOutcome

    clock = [0.0]
    monkeypatch.setattr(b, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    native = {
        "status": "Optimal",
        "mip_dual_bound": 10,
        "solution_valid": True,
        "incumbent_available": True,
        "primal_solution_status": 2,
    }
    monkeypatch.setattr(
        h,
        "solve_native",
        lambda *a, **kw: NativeOutcome(
            "optimal", (2, 1), 10, 4, True, True, "solver", native
        ),
    )
    original = b.validate_baseline_result

    def slow_validation(data, result):
        original(data, result)
        clock[0] += 2

    monkeypatch.setattr(b, "validate_baseline_result", slow_validation)
    result = b.solve_baseline(
        baseline_data, "highs", config=BaselineConfig(time_limit_s=1)
    )
    assert result.wall_time_s == 2
    assert result.metadata["timings"]["postprocess_s"] == 2
    assert result.status == "timeout" and not result.proven_optimal


def test_certificate_requires_native_incumbent(baseline_data):
    result = replace(
        valid_result(),
        status="optimal",
        proven_optimal=True,
        metadata={
            "native": {
                "status": "Optimal",
                "mip_dual_bound": 10,
                "solution_valid": False,
                "incumbent_available": False,
                "primal_solution_status": 0,
            }
        },
    )
    with pytest.raises(ValueError, match="certificate"):
        validate_baseline_result(baseline_data, result)


def test_malformed_metadata_is_a_value_error(baseline_data):
    for metadata in (None, {"not_json": object()}):
        with pytest.raises(ValueError, match="metadata"):
            validate_baseline_result(
                baseline_data, replace(valid_result(), metadata=metadata)
            )


def test_oversized_numeric_config():
    with pytest.raises(ValueError, match="time_limit_s"):
        BaselineConfig(time_limit_s=10**1000)
