from itertools import product

import numpy as np
import pytest

from quresal.qubo import build_qubo, interpret_allocation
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
            + 21 * ((sum(x[:3]) - 1) ** 2 + (sum(x[3:]) - 1) ** 2)
            + 21 * (cost + slack - budget) ** 2
        )
        assert qubo.energy(bits) == pytest.approx(expected)


def test_unit_budget_shortcut_energy():
    qubo = make_qubo((((2, 1),), ((3, 1),), ((4, 1),)), 1)
    assert qubo.number_of_variables == 6  # No budget slack in this special case.
    for bits in states(qubo):
        chosen = bits[[1, 3, 5]]
        expected = -sum(int(x) * p for x, p in zip(chosen, (2, 3, 4), strict=True))
        expected += 10 * sum((sum(bits[i : i + 2]) - 1) ** 2 for i in (0, 2, 4))
        expected += 10 * sum(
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
        allocation = interpret_allocation(qubo, bits).reshape(len(items), -1)
        assert all(sum(row) == 1 for row in allocation)
        actual = tuple(int(np.flatnonzero(row)[0]) for row in allocation)
        assert sum(items[i][j - 1][1] for i, j in enumerate(actual) if j) <= budget
        assert sum(items[i][j - 1][0] for i, j in enumerate(actual) if j) == optimum


def test_automatic_sufficient_penalty():
    qubo = make_qubo((((21, 1), (21, 1)),), 2)
    assert qubo.converter.penalty == 43
    assert min(qubo.energy(bits) for bits in states(qubo)) == -21
    assert qubo.energy(np.array([0, 1, 1, 0, 0])) == 1
    # Historical unsafe polynomial, independently of the public builder.
    assert -42 + 20 == -22 < -21


@pytest.mark.parametrize(
    "penalty", [20, 42, 0, -1, True, float("nan"), float("inf"), 10**1000]
)
def test_penalty_override_validation(penalty):
    qubo = make_qubo((((21, 1), (21, 1)),), 2)
    with pytest.raises(ValueError, match="penalty"):
        build_qubo(qubo.allocation_model, penalty=penalty)


def test_sufficient_override():
    qubo = make_qubo((((21, 1), (21, 1)),), 2)
    assert build_qubo(qubo.allocation_model, penalty=44).converter.penalty == 44


def test_converted_variable_names(baseline_data):
    qubo = build_qubo(build_selective_mckp_model(baseline_data))
    assert isinstance(qubo.variable_names, tuple)
    assert len(qubo.variable_names) == qubo.number_of_variables
    assert qubo.variable_names[:6] == tuple(
        f"choice_{i}_{j}" for i in range(2) for j in range(3)
    )
    assert len(set(qubo.variable_names)) == qubo.number_of_variables
