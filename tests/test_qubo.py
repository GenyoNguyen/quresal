from itertools import product

import numpy as np
import pytest

from quresal.qubo import QuboResult, build_qubo, interpret_allocation
from quresal.selective_mckp import SelectiveMckpData, build_selective_mckp_model


def make_qubo(items, budget):
    data = SelectiveMckpData(
        len(items), len(items[0]), budget, items, "uncorrelated", 0.5, 7, "test"
    )
    return build_qubo(build_selective_mckp_model(data))


def states(qubo):
    assert qubo.number_of_variables <= 10
    return [
        np.array(bits, dtype=np.int8)
        for bits in product((0, 1), repeat=qubo.number_of_variables)
    ]


@pytest.mark.parametrize(
    "budget,weights", [(1, (1,)), (2, (1, 1)), (3, (1, 2)), (4, (1, 2, 1))]
)
def test_energy_matches_independent_slack_formula(budget, weights):
    qubo = make_qubo((((8, 4), (3, 1)), ((7, 3), (2, 2))), budget)
    assert qubo.number_of_variables == 6 + len(weights)
    assert {
        sum(w * b for w, b in zip(weights, bits, strict=True))
        for bits in product((0, 1), repeat=len(weights))
    } == set(range(budget + 1))
    for bits in states(qubo):
        x = bits[:6].tolist()
        profit = sum(int(b) * p for b, p in zip(x, (0, 8, 3, 0, 7, 2), strict=True))
        cost = sum(int(b) * c for b, c in zip(x, (0, 4, 1, 0, 3, 2), strict=True))
        slack = sum(int(b) * w for b, w in zip(bits[6:], weights, strict=True))
        expected = (
            -profit
            + 20 * ((sum(x[:3]) - 1) ** 2 + (sum(x[3:]) - 1) ** 2)
            + 20 * (cost + slack - budget) ** 2
        )
        assert qubo.energy(bits) == pytest.approx(expected)


def test_unit_budget_shortcut_energy():
    qubo = make_qubo((((2, 1),), ((3, 1),), ((4, 1),)), 1)
    assert qubo.number_of_variables == 6  # No budget slack in this special case.
    for bits in states(qubo):
        chosen = bits[[1, 3, 5]]
        expected = -sum(int(x) * p for x, p in zip(chosen, (2, 3, 4), strict=True))
        expected += 20 * sum((sum(bits[i : i + 2]) - 1) ** 2 for i in (0, 2, 4))
        expected += 20 * sum(
            int(chosen[i]) * int(chosen[j]) for i in range(3) for j in range(i + 1, 3)
        )
        assert qubo.energy(bits) == pytest.approx(expected)


@pytest.mark.parametrize(
    "items,budget,optimum",
    [
        ((((8, 4), (3, 1)), ((7, 3), (2, 2))), 4, 10),
        ((((8, 4), (3, 2)),), 1, 0),
        ((((3, 0), (3, 0)),), 1, 3),
        ((((0, 0), (0, 1)),), 2, 0),
    ],
)
def test_tiny_global_minima_match_selective_optimum(items, budget, optimum):
    # An independent selective enumeration never uses the mapper objective.
    choices = product(range(len(items[0]) + 1), repeat=len(items))
    totals = [
        (
            sum(items[i][j - 1][0] for i, j in enumerate(c) if j),
            sum(items[i][j - 1][1] for i, j in enumerate(c) if j),
        )
        for c in choices
    ]
    assert max(p for p, c in totals if c <= budget) == optimum
    qubo = make_qubo(items, budget)
    evaluated = [(qubo.energy(bits), bits) for bits in states(qubo)]
    minimum = min(e for e, _ in evaluated)
    assert minimum == -optimum
    for energy, bits in evaluated:
        if energy != minimum:
            continue
        allocation = interpret_allocation(qubo, QuboResult(bits, energy)).reshape(
            len(items), -1
        )
        assert all(sum(row) == 1 for row in allocation)
        actual = tuple(int(np.flatnonzero(row)[0]) for row in allocation)
        assert sum(items[i][j - 1][1] for i, j in enumerate(actual) if j) <= budget
        assert sum(items[i][j - 1][0] for i, j in enumerate(actual) if j) == optimum


def test_fixed_default_can_have_infeasible_minimum():
    qubo = make_qubo((((21, 1), (21, 1)),), 2)
    evaluated = [(qubo.energy(bits), bits) for bits in states(qubo)]
    assert min(e for e, _ in evaluated) == -22
    assert qubo.energy(np.array([0, 1, 0, 1, 0])) == -21
    for energy, bits in evaluated:
        if energy == -22:
            allocation = interpret_allocation(qubo, QuboResult(bits, energy))
            assert allocation.tolist() == [0, 1, 1]
            assert not qubo.allocation_model.problem.get_feasibility_info(allocation)[0]


def test_converted_variable_names(baseline_data):
    qubo = build_qubo(build_selective_mckp_model(baseline_data))
    assert isinstance(qubo.variable_names, tuple)
    assert len(qubo.variable_names) == qubo.number_of_variables
    assert qubo.variable_names[:6] == tuple(
        f"choice_{i}_{j}" for i in range(2) for j in range(3)
    )
    assert len(set(qubo.variable_names)) == qubo.number_of_variables


def test_deadline_before_initialization(monkeypatch):
    from types import SimpleNamespace

    import quresal.qubo as q

    qubo = make_qubo((((3, 2),),), 2)
    monkeypatch.setattr(
        q, "time", SimpleNamespace(perf_counter=lambda: 10.0), raising=False
    )
    with pytest.raises(TimeoutError):
        q.solve_qubo(qubo, deadline=10.0)


def test_deadline_after_initialization(monkeypatch):
    from types import SimpleNamespace

    import quresal.qubo as q

    qubo = make_qubo((((3, 2),),), 2)
    clock = [0.0]
    original = q.QuboModel.energy

    def energy(self, bits):
        clock[0] = 10.0
        return original(self, bits)

    monkeypatch.setattr(
        q, "time", SimpleNamespace(perf_counter=lambda: clock[0]), raising=False
    )
    monkeypatch.setattr(q.QuboModel, "energy", energy)
    result = q.solve_qubo(qubo, reads=4, sweeps=5, deadline=10.0)
    assert result.timed_out and result.sweeps_completed == 0
    assert result.energy == pytest.approx(original(qubo, result.bits))


def test_deadline_returns_current_candidate(monkeypatch):
    from types import SimpleNamespace

    import quresal.qubo as q

    qubo = make_qubo((((3, 2),),), 2)
    clock = [0.0]
    real_rng = np.random.default_rng(7)

    class RecordingRng:
        calls = 0
        states = None

        def integers(self, *args, **kwargs):
            result = real_rng.integers(*args, **kwargs)
            if isinstance(kwargs.get("size"), tuple):
                self.states = result
            return result

        def random(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                clock[0] = 10.0
            return real_rng.random(*args, **kwargs)

    rng = RecordingRng()
    monkeypatch.setattr(q.np.random, "default_rng", lambda seed: rng)
    monkeypatch.setattr(
        q, "time", SimpleNamespace(perf_counter=lambda: clock[0]), raising=False
    )
    result = q.solve_qubo(qubo, reads=8, sweeps=5, deadline=10.0)
    assert result.timed_out and result.sweeps_completed == 2
    assert result.bits.dtype == np.int8
    energies = [qubo.energy(bits) for bits in rng.states]
    assert result.energy == pytest.approx(min(energies))
    np.testing.assert_array_equal(result.bits, rng.states[np.argmin(energies)])


def test_deadline_checked_at_return(monkeypatch):
    from types import SimpleNamespace

    import quresal.qubo as q

    qubo = make_qubo((((3, 2),),), 2)
    readings = iter((0.0, 10.0))  # Start, then return from a zero-sweep run.
    monkeypatch.setattr(
        q, "time", SimpleNamespace(perf_counter=lambda: next(readings)), raising=False
    )
    result = q.solve_qubo(qubo, reads=4, sweeps=0, deadline=10.0)
    assert result.timed_out and result.sweeps_completed == 0


def test_zero_sweeps():
    from quresal.qubo import solve_qubo

    qubo = make_qubo((((3, 2),),), 2)
    result = solve_qubo(qubo, reads=4, sweeps=0)
    expected = np.random.default_rng(7).integers(
        0, 2, size=(4, qubo.number_of_variables), dtype=np.int8
    )
    best = min(expected, key=qubo.energy)
    np.testing.assert_array_equal(result.bits, best)
    assert result.energy == qubo.energy(best)
    assert result.sweeps_completed == 0 and not result.timed_out


def test_unexpired_seeded_run_unchanged():
    from quresal.qubo import solve_qubo

    qubo = make_qubo((((3, 2),),), 2)
    original = solve_qubo(qubo, reads=8, sweeps=30)
    bounded = solve_qubo(qubo, reads=8, sweeps=30, deadline=1e30)
    np.testing.assert_array_equal(original.bits, bounded.bits)
    assert original.energy == bounded.energy
    assert original.sweeps_completed == bounded.sweeps_completed == 30
    assert not original.timed_out and not bounded.timed_out


@pytest.mark.parametrize("deadline", [True, "10", float("nan"), float("inf"), 10**1000])
def test_invalid_deadline(deadline):
    from quresal.qubo import solve_qubo

    with pytest.raises(ValueError, match="deadline"):
        solve_qubo(make_qubo((((3, 2),),), 2), deadline=deadline)
