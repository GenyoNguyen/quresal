from dataclasses import replace

import pytest

from quresal.baselines import BaselineConfig, solve_baseline, validate_baseline_result


def test_partition_optimum(baseline_data):
    result = solve_baseline(baseline_data, "partition_optimal")
    assert (result.profit, result.total_cost, result.choices) == (5, 3, (2, 2))
    assert [b["B_k"] for b in result.metadata["batches"]] == [2, 2]
    assert result.metadata["partition_subproblems_optimal"]
    assert result.status == "feasible" and not result.proven_optimal


def test_partition_membership_and_mapping(baseline_data):
    data = replace(
        baseline_data, N=5, M=1, B=100, items=tuple(((i + 1, 1),) for i in range(5))
    )
    result = solve_baseline(data, "partition_optimal")
    assert [b["class_indices"] for b in result.metadata["batches"]] == [
        [0, 1, 2],
        [3, 4],
    ]
    assert result.choices == (1, 1, 1, 1, 1)
    assert (result.profit, result.total_cost) == (15, 5)
    validate_baseline_result(data, result)


@pytest.mark.parametrize(
    "items,expected",
    [
        ((((8, 1),), ((7, 1),)), 0),
        ((((5, 0),), ((7, 2),)), 5),
    ],
)
def test_partition_zero_caps(baseline_data, items, expected):
    data = replace(baseline_data, M=1, B=1, items=items)
    result = solve_baseline(data, "partition_optimal")
    assert [b["B_k"] for b in result.metadata["batches"]] == [0, 0]
    assert result.profit == expected and result.total_cost == 0
    validate_baseline_result(data, result)


def test_partition_k_one(baseline_data):
    result = solve_baseline(
        baseline_data, "partition_optimal", config=BaselineConfig(partitions=1)
    )
    assert result.profit == 10 and result.total_cost == 4
    assert not result.proven_optimal


def test_hld_hand_trajectory(baseline_data):
    result = solve_baseline(
        baseline_data,
        "hld",
        config=BaselineConfig(
            partitions=2, hld_alpha=1, hld_iterations=4, hld_lambda_max=4
        ),
    )
    hld = result.metadata["hld"]
    assert [p["lambda_mid"] for p in hld["trajectory"]] == [2, 1, 1.5, 1.75]
    assert [p["total_cost"] for p in hld["trajectory"]] == [4, 7, 7, 4]
    assert hld["lambda_est"] == 1.75
    assert hld["estimated_costs"] == [1, 3]
    assert [b["B_k"] for b in result.metadata["batches"]] == [1, 3]
    assert (result.profit, result.total_cost, result.choices) == (10, 4, (2, 1))
    assert not result.proven_optimal


@pytest.mark.parametrize("alpha", [0, 0.9, 1])
@pytest.mark.parametrize("budget", [1, 3, 4])
def test_hld_allocation_boundaries(baseline_data, alpha, budget):
    data = replace(baseline_data, B=budget)
    result = solve_baseline(
        data, "hld", config=BaselineConfig(partitions=20, hld_alpha=alpha)
    )
    caps = [b["B_k"] for b in result.metadata["batches"]]
    assert len(caps) == 2 and all(type(c) is int and c >= 0 for c in caps)
    assert sum(caps) <= budget
    if alpha == 0:
        assert caps == [budget // 2] * 2
    validate_baseline_result(data, result)


def test_hld_zero_demand_and_free_choice(baseline_data):
    data = replace(baseline_data, M=1, B=1, items=(((5, 0),), ((0, 2),)))
    result = solve_baseline(data, "hld")
    assert result.metadata["hld"]["fallback_equal_split"]
    assert result.metadata["hld"]["lambda_max"] == 1
    assert result.profit == 5 and result.total_cost == 0
    assert [b["B_k"] for b in result.metadata["batches"]] == [0, 0]


def test_hld_k_one(baseline_data):
    for alpha in (0, 0.9, 1):
        result = solve_baseline(
            baseline_data, "hld", config=BaselineConfig(partitions=1, hld_alpha=alpha)
        )
        assert result.profit == 10
        assert result.metadata["batches"][0]["B_k"] == 4
        assert not result.proven_optimal


def test_hld_lambda_override(baseline_data):
    result = solve_baseline(
        baseline_data, "hld", config=BaselineConfig(hld_lambda_max=0.01)
    )
    assert result.metadata["hld"]["lambda_max"] == 0.01
    assert result.metadata["hld"]["lambda_at_upper"]
    assert not result.metadata["hld"]["bracket_sufficient"]
    validate_baseline_result(baseline_data, result)


def test_shared_deadline(baseline_data, monkeypatch):
    from types import SimpleNamespace

    from quresal import _baseline_decomposition as d
    from quresal._baseline_types import NativeOutcome, result_metadata

    clock = [0.0]
    calls = []
    monkeypatch.setattr(d, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def fake(items, budget, *, deadline, seed):
        calls.append(deadline - clock[0])
        clock[0] += 2
        return NativeOutcome("optimal", (2,), 3, 1, True, True, "solver")

    monkeypatch.setattr(d, "solve_native", fake)
    config = BaselineConfig()
    meta = result_metadata(baseline_data, config)
    result = d.solve_decomposition(baseline_data, "partition_optimal", config, 1, meta)
    assert calls == [1]
    assert result.status == "timeout" and result.source == "mixed_fallback"
    assert result.choices == (2, 0)


def test_parallel_mapping(baseline_data, monkeypatch):
    from threading import Barrier, get_ident

    from quresal import _baseline_decomposition as d
    from quresal._baseline_types import NativeOutcome

    barrier = Barrier(2)
    threads = set()

    def fake(items, budget, *, deadline, seed):
        threads.add(get_ident())
        barrier.wait(timeout=1)
        return NativeOutcome(
            "optimal",
            (1,) * len(items),
            sum(g[0][0] for g in items),
            len(items),
            True,
            True,
            "solver",
        )

    monkeypatch.setattr(d, "solve_native", fake)
    data = replace(
        baseline_data, N=4, M=1, B=8, items=tuple(((i + 1, 1),) for i in range(4))
    )
    result = solve_baseline(
        data, "partition_optimal", config=BaselineConfig(batch_jobs=2)
    )
    assert len(threads) == 2
    assert result.choices == (1, 1, 1, 1) and result.profit == 10
    assert [b["class_indices"] for b in result.metadata["batches"]] == [[0, 1], [2, 3]]


def test_batch_status_precedence(baseline_data, monkeypatch):
    from quresal import _baseline_decomposition as d
    from quresal._baseline_types import NativeOutcome

    sequence = iter(
        [
            NativeOutcome("timeout", (0,), 0, 0, False, False, "all_skip_fallback"),
            NativeOutcome(
                "error", None, None, None, False, False, None, error="injected"
            ),
        ]
    )
    monkeypatch.setattr(d, "solve_native", lambda *a, **kw: next(sequence))
    result = solve_baseline(baseline_data, "partition_optimal")
    assert result.status == "error" and result.choices is None
    sequence = iter([NativeOutcome("optimal", (2,), 999, 1, True, True, "solver")] * 2)
    result = solve_baseline(baseline_data, "partition_optimal")
    assert result.status == "error" and result.choices is None


def test_hld_phase_deadline(baseline_data, monkeypatch):
    from types import SimpleNamespace

    from quresal import _baseline_decomposition as d
    from quresal._baseline_types import result_metadata

    clock = iter([0, 0, 0, 2] + [2] * 20)
    monkeypatch.setattr(d, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    monkeypatch.setattr(
        d, "solve_native", lambda *a, **kw: pytest.fail("expired phase started a batch")
    )
    config = BaselineConfig()
    meta = result_metadata(baseline_data, config)
    result = d.solve_decomposition(baseline_data, "hld", config, 1, meta)
    assert result.status == "timeout" and result.source == "all_skip_fallback"
    assert len(meta["hld"]["trajectory"]) < config.hld_iterations


def test_real_parallel(baseline_data):
    result = solve_baseline(
        baseline_data,
        "hld",
        config=BaselineConfig(
            batch_jobs=2, hld_alpha=1, hld_iterations=4, hld_lambda_max=4
        ),
    )
    assert result.profit == 10 and result.total_cost == 4
    validate_baseline_result(baseline_data, result)
