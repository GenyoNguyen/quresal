import hashlib
import json
from dataclasses import FrozenInstanceError
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from quresal.selective_mckp import load_selective_mckp_data

DATA_DIR = Path(__file__).parents[1] / "data"
SAMPLE = DATA_DIR / "selective_mckp_4x2.json"


@pytest.fixture
def raw_instance():
    return {
        "N": 2,
        "M": 2,
        "B": 4,
        "items": [[[8, 4], [3, 1]], [[7, 3], [2, 2]]],
        "correlation": "uncorrelated",
        "f": 0.5,
        "seed": 7,
        "generator_version": "0.1.0",
    }


def save_instance(tmp_path, raw):
    path = tmp_path / "instance.json"
    path.write_text(json.dumps(raw))
    return path


def test_load_preserves_upstream_instance(tmp_path, raw_instance):
    raw_instance["extra_metadata"] = "ignored"
    data = load_selective_mckp_data(save_instance(tmp_path, raw_instance))
    assert (data.N, data.M, data.B) == (2, 2, 4)
    assert data.items == (((8, 4), (3, 1)), ((7, 3), (2, 2)))
    assert (data.correlation, data.f, data.seed, data.generator_version) == (
        "uncorrelated",
        0.5,
        7,
        "0.1.0",
    )
    with pytest.raises(FrozenInstanceError):
        data.B = 5


@pytest.mark.parametrize(
    "field", ["N", "M", "B", "items", "correlation", "f", "seed", "generator_version"]
)
def test_invalid_missing_field(tmp_path, raw_instance, field):
    del raw_instance[field]
    with pytest.raises(ValueError, match=field):
        load_selective_mckp_data(save_instance(tmp_path, raw_instance))


@pytest.mark.parametrize(
    ("field", "value"),
    [(field, value) for field in ("N", "M", "B") for value in (0, -1, True, 2.5, "2")]
    + [("seed", value) for value in (-1, True, 1.5, "7")]
    + [("f", value) for value in (0, -0.5, True, "0.5", float("inf"), float("nan"))]
    + [("correlation", value) for value in ("unknown", [], None)]
    + [("generator_version", value) for value in ("", None, 1)],
)
def test_invalid_instance(tmp_path, raw_instance, field, value):
    raw_instance[field] = value
    with pytest.raises(ValueError, match=field):
        load_selective_mckp_data(save_instance(tmp_path, raw_instance))


@pytest.mark.parametrize(
    ("items", "location"),
    [
        (None, "items"),
        ([], "items"),
        ([[], []], r"items\[0\]"),
        ([None, [[7, 3], [2, 2]]], r"items\[0\]"),
        ([[[8], [3, 1]], [[7, 3], [2, 2]]], r"items\[0\]\[0\]"),
        ([[[8, 4, 1], [3, 1]], [[7, 3], [2, 2]]], r"items\[0\]\[0\]"),
        ([[[8, -1], [3, 1]], [[7, 3], [2, 2]]], r"items\[0\]\[0\]\[1\]"),
        ([[[True, 4], [3, 1]], [[7, 3], [2, 2]]], r"items\[0\]\[0\]\[0\]"),
        ([[[8, 1.5], [3, 1]], [[7, 3], [2, 2]]], r"items\[0\]\[0\]\[1\]"),
        ([[["8", 4], [3, 1]], [[7, 3], [2, 2]]], r"items\[0\]\[0\]\[0\]"),
    ],
)
def test_invalid_item_shape_or_coefficient(tmp_path, raw_instance, items, location):
    raw_instance["items"] = items
    with pytest.raises(ValueError, match=location):
        load_selective_mckp_data(save_instance(tmp_path, raw_instance))


@pytest.mark.parametrize("raw", [None, [], 1])
def test_invalid_root(tmp_path, raw):
    with pytest.raises(ValueError, match="instance"):
        load_selective_mckp_data(save_instance(tmp_path, raw))


@pytest.mark.parametrize(
    "correlation", ["uncorrelated", "weakly", "strongly", "inversely_strongly"]
)
def test_load_zero_coefficients_and_correlations(tmp_path, raw_instance, correlation):
    raw_instance["items"][0][0] = [0, 0]
    raw_instance["correlation"] = correlation
    data = load_selective_mckp_data(save_instance(tmp_path, raw_instance))
    assert data.items[0][0] == (0, 0)
    assert data.correlation == correlation


def test_saved_sample_provenance():
    raw = json.loads(SAMPLE.read_text())
    provenance = json.loads(SAMPLE.with_suffix(".provenance.json").read_text())
    assert (raw["N"], raw["M"]) == (4, 2)
    assert len(raw["items"]) == 4
    assert all(len(group) == 2 for group in raw["items"])
    assert provenance["parameters"] == {
        "N": 4,
        "M": 2,
        "R": 10,
        "correlation": "uncorrelated",
        "f": 0.5,
        "seed": 7,
    }
    assert provenance["release"] == "v1.1.2"
    assert provenance["commit"] == "c1764180c027f7e24ae8b134c01b96b15bc291df"
    assert (
        provenance["sample_sha256"] == hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
    )
    assert provenance["generator_version"] == raw["generator_version"] == "0.1.0"
    assert set(provenance["source_sha256"]) == {
        "code/instances/generator.py",
        "code/instances/schema.py",
    }
    assert all(len(value) == 64 for value in provenance["source_sha256"].values())
    assert set(provenance["runtime"]) == {"python", "numpy", "pydantic"}


def test_weighted_choices_match_independent_enumeration(tmp_path, raw_instance):
    from quresal.selective_mckp import build_selective_mckp_model

    data = load_selective_mckp_data(save_instance(tmp_path, raw_instance))
    original_items = data.items
    model = build_selective_mckp_model(data)
    assert model.variables_by_group == (
        ("choice_0_0", "choice_0_1", "choice_0_2"),
        ("choice_1_0", "choice_1_1", "choice_1_2"),
    )
    assert list(model.problem.variables_index) == [
        name for group in model.variables_by_group for name in group
    ]
    feasible_profits = []
    for bits in product((0, 1), repeat=6):
        cost = sum(
            bit * value for bit, value in zip(bits, (0, 4, 1, 0, 3, 2), strict=True)
        )
        profit = sum(
            bit * value for bit, value in zip(bits, (0, 8, 3, 0, 7, 2), strict=True)
        )
        expected = sum(bits[:3]) == sum(bits[3:]) == 1 and cost <= 4
        feasible, _, _ = model.problem.get_feasibility_info(list(bits))
        assert bool(feasible) == expected, bits
        assert model.problem.objective.evaluate(list(bits)) == profit
        if expected:
            feasible_profits.append((profit, bits))
    assert max(feasible_profits) == (10, (0, 0, 1, 0, 1, 0))
    assert data.items == original_items
    assert data.items == (((8, 4), (3, 1)), ((7, 3), (2, 2)))


def test_skip_when_all_options_exceed_budget(tmp_path, raw_instance):
    from quresal.selective_mckp import build_selective_mckp_model

    raw_instance["B"] = 1
    raw_instance["items"] = [[[8, 4], [3, 2]], [[7, 3], [2, 2]]]
    model = build_selective_mckp_model(
        load_selective_mckp_data(save_instance(tmp_path, raw_instance))
    )
    feasible_vectors = [
        bits
        for bits in product((0, 1), repeat=6)
        if model.problem.get_feasibility_info(list(bits))[0]
    ]
    assert feasible_vectors == [(1, 0, 0, 1, 0, 0)]
    assert model.problem.objective.evaluate(list(feasible_vectors[0])) == 0


def test_sample_has_twelve_decision_bits():
    from quresal.selective_mckp import build_selective_mckp_model

    model = build_selective_mckp_model(load_selective_mckp_data(SAMPLE))
    assert model.problem.get_num_vars() == 12
    assert len(model.variables_by_group) == 4
    assert all(len(group) == 3 for group in model.variables_by_group)


def test_sample_qubo_round_trip():
    from quresal.qubo import build_qubo, interpret_allocation, solve_qubo
    from quresal.selective_mckp import build_selective_mckp_model

    data = load_selective_mckp_data(SAMPLE)
    model = build_selective_mckp_model(data)
    penalty = 1 + sum(profit for group in data.items for profit, _ in group)
    qubo = build_qubo(model, penalty=penalty)
    result = solve_qubo(qubo, reads=256, sweeps=2000, seed=7)
    bits = interpret_allocation(qubo, result)
    assert qubo.number_of_variables >= 12
    assert result.bits.shape == (qubo.number_of_variables,)
    assert np.isin(result.bits, [0, 1]).all()
    assert np.isfinite(result.energy)
    assert qubo.energy(result.bits) == pytest.approx(result.energy)
    assert bits.shape == (12,)
    assert np.isin(bits, [0, 1]).all()
    # Independently fixed coefficient vectors from the saved upstream table.
    profit = np.dot(bits, [0, 10, 7, 0, 7, 9, 0, 6, 8, 0, 9, 3])
    cost = np.dot(bits, [0, 1, 4, 0, 3, 9, 0, 10, 1, 0, 5, 9])
    assert model.problem.objective.evaluate(bits) == profit
    budget_constraint = model.problem.get_linear_constraint("resource_budget")
    assert budget_constraint.evaluate(bits) == cost
    feasible, _, _ = model.problem.get_feasibility_info(bits)
    assert isinstance(feasible, (bool, np.bool_))
    expected = all(sum(group) == 1 for group in bits.reshape(4, 3)) and cost <= 10
    assert bool(feasible) == bool(expected)


def test_removed_ram_api_is_unavailable():
    import importlib

    with pytest.raises(ModuleNotFoundError, match="quresal.model"):
        importlib.import_module("quresal.model")
